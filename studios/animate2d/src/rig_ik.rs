//! 2D skeletal rigging, closed-form 2-Bone Analytic IK, multi-bone FABRIK IK with
//! angular joint limits, secondary spring physics (hair/cape/ear follow-through),
//! automatic bone-distance Linear Blend Skinning, and barycentric software rasterization.

use std::collections::HashMap;
use std::f32::consts::PI;

use rayon::prelude::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use serde::{Deserialize, Serialize};

use crate::math::{
    Rgba8, Vec2, blend_over_pixel, f32_to_u8, lerp_angle_rad, point_segment_distance_sq, sanitize_f32,
    wrap_angle_rad,
};

/// Angular joint limit relative to the parent bone's world direction (radians).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointLimit {
    pub min_angle_rad: f32,
    pub max_angle_rad: f32,
}

impl JointLimit {
    pub fn new(min_deg: f32, max_deg: f32) -> Self {
        let lo = sanitize_f32(min_deg, -180.0).clamp(-180.0, 180.0).to_radians();
        let hi = sanitize_f32(max_deg, 180.0).clamp(-180.0, 180.0).to_radians();
        if lo <= hi {
            Self { min_angle_rad: lo, max_angle_rad: hi }
        } else {
            Self { min_angle_rad: hi, max_angle_rad: lo }
        }
    }

    #[inline]
    pub fn clamp(self, rel_angle_rad: f32) -> f32 {
        let lo = sanitize_f32(self.min_angle_rad, -PI).min(sanitize_f32(self.max_angle_rad, PI));
        let hi = sanitize_f32(self.min_angle_rad, -PI).max(sanitize_f32(self.max_angle_rad, PI));
        wrap_angle_rad(rel_angle_rad).clamp(lo, hi)
    }
}

/// Secondary spring-damper follow-through settings for hair, capes, ribbons, or ears.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringBoneConfig {
    pub enabled: bool,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: Vec2,
    pub max_displacement: f32,
}

impl Default for SpringBoneConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            stiffness: 90.0,
            damping: 11.0,
            gravity: Vec2::new(0.0, 140.0),
            max_displacement: 64.0,
        }
    }
}

/// Runtime state for a spring-simulated bone tip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpringState {
    pub tip_pos: Vec2,
    pub velocity: Vec2,
    pub initialized: bool,
}

/// Single bone in a hierarchical 2D skeleton.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub id: u32,
    pub name: String,
    pub parent: Option<u32>,
    pub local_pos: Vec2,
    pub local_rotation: f32,
    pub length: f32,
    pub rest_local_pos: Vec2,
    pub rest_local_rotation: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<JointLimit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spring: Option<SpringBoneConfig>,
}

impl Bone {
    pub fn new(
        id: u32,
        name: impl Into<String>,
        parent: Option<u32>,
        local_pos: Vec2,
        local_rotation: f32,
        length: f32,
    ) -> Self {
        let clean_pos = local_pos.sanitize();
        let clean_rot = wrap_angle_rad(local_rotation);
        let clean_len = sanitize_f32(length, 32.0).clamp(1.0, 4096.0);
        Self {
            id,
            name: name.into(),
            parent,
            local_pos: clean_pos,
            local_rotation: clean_rot,
            length: clean_len,
            rest_local_pos: clean_pos,
            rest_local_rotation: clean_rot,
            limit: None,
            spring: None,
        }
    }
}

/// Resolved world-space geometry of a bone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoneWorldTransform {
    pub bone_id: u32,
    pub head: Vec2,
    pub tail: Vec2,
    pub world_rotation: f32,
    pub length: f32,
}

/// Inverse kinematics solver strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IkSolverKind {
    TwoBoneAnalytic,
    #[default]
    Fabrik,
}

/// An IK chain constraint over an ordered root-to-tip sequence of bone IDs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IkChain {
    pub id: u32,
    pub name: String,
    pub bone_ids: Vec<u32>,
    pub target: Vec2,
    pub pole_flip: bool,
    pub solver: IkSolverKind,
    pub tolerance: f32,
    pub max_iterations: u32,
    pub weight: f32,
}

/// Diagnostics returned by an IK solve call.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IkSolveResult {
    pub iterations: u32,
    pub final_error: f32,
    pub converged: bool,
    pub effector_pos: Vec2,
}

/// Complete 2D skeletal rig with IK chains and secondary spring state.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
    pub ik_chains: Vec<IkChain>,
    #[serde(default)]
    pub spring_states: Vec<SpringState>,
}

impl Skeleton {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a bone and return its index.
    pub fn add_bone(&mut self, bone: Bone) -> usize {
        self.bones.push(bone);
        self.spring_states.push(SpringState::default());
        self.bones.len().saturating_sub(1)
    }

    pub fn bone_index_by_id(&self, id: u32) -> Option<usize> {
        self.bones.iter().position(|b| b.id == id)
    }

    pub fn reset_to_rest_pose(&mut self) {
        for bone in &mut self.bones {
            bone.local_pos = bone.rest_local_pos;
            bone.local_rotation = bone.rest_local_rotation;
        }
        for state in &mut self.spring_states {
            state.initialized = false;
            state.velocity = Vec2::ZERO;
        }
    }

    /// Compute current pose world-space bone transforms (cycle-safe, non-recursive).
    pub fn compute_world_transforms(&self) -> Vec<BoneWorldTransform> {
        self.compute_transforms_internal(false)
    }

    /// Compute bind/rest pose world-space bone transforms (cycle-safe, non-recursive).
    pub fn compute_rest_world_transforms(&self) -> Vec<BoneWorldTransform> {
        self.compute_transforms_internal(true)
    }

    fn compute_transforms_internal(&self, use_rest: bool) -> Vec<BoneWorldTransform> {
        let count = self.bones.len();
        let mut out = vec![BoneWorldTransform::default(); count];
        if count == 0 {
            return out;
        }
        let mut id_to_idx = HashMap::with_capacity(count);
        for (idx, bone) in self.bones.iter().enumerate() {
            id_to_idx.insert(bone.id, idx);
        }
        let parent_indices: Vec<Option<usize>> = self
            .bones
            .iter()
            .map(|b| b.parent.and_then(|pid| id_to_idx.get(&pid).copied()))
            .collect();

        let mut resolved = vec![false; count];
        let mut remaining = count;

        for _pass in 0..count {
            if remaining == 0 {
                break;
            }
            let mut progressed = false;
            for i in 0..count {
                if resolved[i] {
                    continue;
                }
                let bone = &self.bones[i];
                if let Some(pidx) = parent_indices[i] {
                    if !resolved[pidx] {
                        continue;
                    }
                    out[i] = eval_child_bone(bone, out[pidx], use_rest);
                } else {
                    out[i] = eval_root_bone(bone, use_rest);
                }
                resolved[i] = true;
                remaining = remaining.saturating_sub(1);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }

        // Cycle fallback: resolve any remaining cyclic bones as root bones so no NaN/zero remains.
        for i in 0..count {
            if !resolved[i] {
                out[i] = eval_root_bone(&self.bones[i], use_rest);
            }
        }
        out
    }

    /// Solve a configured IK chain by ID.
    pub fn solve_ik_chain(&mut self, chain_id: u32) -> Result<IkSolveResult, String> {
        let Some(chain) = self.ik_chains.iter().find(|c| c.id == chain_id).cloned() else {
            return Err(format!("IK chain {chain_id} not found"));
        };
        self.solve_chain_spec(&chain)
    }

    /// Solve an IK chain specification directly against this skeleton.
    pub fn solve_chain_spec(&mut self, chain: &IkChain) -> Result<IkSolveResult, String> {
        if chain.bone_ids.is_empty() {
            return Err("IK chain must contain at least one bone".into());
        }
        match chain.solver {
            IkSolverKind::TwoBoneAnalytic if chain.bone_ids.len() == 2 => {
                self.solve_two_bone_ik(chain)
            }
            _ => self.solve_fabrik_ik(chain),
        }
    }

    /// Closed-form law-of-cosines 2-Bone Analytic IK with pole flip and joint limits.
    pub fn solve_two_bone_ik(&mut self, chain: &IkChain) -> Result<IkSolveResult, String> {
        if chain.bone_ids.len() != 2 {
            return Err("2-Bone Analytic IK requires exactly 2 bones".into());
        }
        let Some(i0) = self.bone_index_by_id(chain.bone_ids[0]) else {
            return Err(format!("bone {} not found", chain.bone_ids[0]));
        };
        let Some(i1) = self.bone_index_by_id(chain.bone_ids[1]) else {
            return Err(format!("bone {} not found", chain.bone_ids[1]));
        };
        let target = chain.target.sanitize();
        let weight = sanitize_f32(chain.weight, 1.0).clamp(0.0, 1.0);
        let world = self.compute_world_transforms();
        let root_pos = world[i0].head;
        let parent_rot = self.parent_world_rotation(i0, &world);
        let l1 = self.bones[i0].length.max(1e-4);
        let l2 = self.bones[i1].length.max(1e-4);

        let to_target = target.sub(root_pos);
        let raw_dist = to_target.length();
        let min_reach = (l1 - l2).abs() + 1e-4;
        let max_reach = (l1 + l2 - 1e-4).max(min_reach);
        let d = raw_dist.clamp(min_reach, max_reach);

        let base_angle = if raw_dist > 1e-6 { to_target.angle() } else { world[i0].world_rotation };
        let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
        let cos_b = ((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
        let angle_a = cos_a.acos();
        let bend_b = PI - cos_b.acos();
        let sign = if chain.pole_flip { -1.0 } else { 1.0 };

        let desired_world0 = wrap_angle_rad(base_angle - sign * angle_a);
        let mut local0 = wrap_angle_rad(desired_world0 - parent_rot);
        let mut local1 = wrap_angle_rad(sign * bend_b);

        if let Some(lim0) = self.bones[i0].limit {
            local0 = lim0.clamp(local0);
        }
        if let Some(lim1) = self.bones[i1].limit {
            local1 = lim1.clamp(local1);
        }

        self.bones[i0].local_rotation = lerp_angle_rad(self.bones[i0].local_rotation, local0, weight);
        self.bones[i1].local_rotation = lerp_angle_rad(self.bones[i1].local_rotation, local1, weight);

        let after = self.compute_world_transforms();
        let effector = after[i1].tail;
        let final_error = effector.distance(target);
        let tol = sanitize_f32(chain.tolerance, 0.5).clamp(1e-4, 100.0);
        Ok(IkSolveResult {
            iterations: 1,
            final_error,
            converged: final_error <= tol,
            effector_pos: effector,
        })
    }

    /// Multi-bone FABRIK (Forward And Backward Reaching Inverse Kinematics) with per-joint
    /// angular limits and root pinning. Handles 1 to 500+ bones without matrix inversions.
    pub fn solve_fabrik_ik(&mut self, chain: &IkChain) -> Result<IkSolveResult, String> {
        let indices = self.resolve_chain_indices(&chain.bone_ids)?;
        let n = indices.len();
        let target = chain.target.sanitize();
        let tol = sanitize_f32(chain.tolerance, 0.25).clamp(1e-4, 100.0);
        let max_iters = chain.max_iterations.clamp(1, 256);
        let weight = sanitize_f32(chain.weight, 1.0).clamp(0.0, 1.0);

        let world = self.compute_world_transforms();
        let parent_base_rot = self.parent_world_rotation(indices[0], &world);
        let origin = world[indices[0]].head;

        let mut pts = Vec::with_capacity(n + 1);
        let mut lens = Vec::with_capacity(n);
        pts.push(origin);
        for &bi in &indices {
            pts.push(world[bi].tail);
            lens.push(self.bones[bi].length.max(1e-4));
        }

        let mut iterations = 0u32;
        for iter in 1..=max_iters {
            iterations = iter;
            fabrik_backward_pass(&mut pts, &lens, target);
            fabrik_forward_pass(&mut pts, &lens, &indices, &self.bones, origin, parent_base_rot);
            if pts[n].distance(target) <= tol {
                break;
            }
        }

        // Write solved angles back to local bone rotations with blend weight.
        let mut running_parent_rot = parent_base_rot;
        for k in 0..n {
            let bi = indices[k];
            let seg = pts[k + 1].sub(pts[k]);
            let world_angle = if seg.length_sq() > 1e-10 { seg.angle() } else { running_parent_rot };
            let mut local_rot = wrap_angle_rad(world_angle - running_parent_rot);
            if let Some(lim) = self.bones[bi].limit {
                local_rot = lim.clamp(local_rot);
            }
            let blended = lerp_angle_rad(self.bones[bi].local_rotation, local_rot, weight);
            self.bones[bi].local_rotation = blended;
            running_parent_rot = wrap_angle_rad(running_parent_rot + blended);
        }

        let after = self.compute_world_transforms();
        let effector = after[indices[n - 1]].tail;
        let final_error = effector.distance(target);
        Ok(IkSolveResult {
            iterations,
            final_error,
            converged: final_error <= tol,
            effector_pos: effector,
        })
    }

    /// Advance secondary spring physics (hair, capes, ears) by `dt_sec`.
    pub fn step_spring_physics(&mut self, dt_sec: f32) {
        let dt = sanitize_f32(dt_sec, 0.0).clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        if self.spring_states.len() != self.bones.len() {
            self.spring_states.resize(self.bones.len(), SpringState::default());
        }
        let world = self.compute_world_transforms();
        for i in 0..self.bones.len() {
            let Some(cfg) = self.bones[i].spring else { continue };
            if !cfg.enabled {
                continue;
            }
            let head = world[i].head;
            let parent_rot = self.parent_world_rotation(i, &world);
            let rest_world_rot = wrap_angle_rad(parent_rot + self.bones[i].rest_local_rotation);
            let length = self.bones[i].length.max(1e-4);
            let rest_tip = head.add(Vec2::from_angle(rest_world_rot).scale(length));

            let state = &mut self.spring_states[i];
            if !state.initialized || !state.tip_pos.is_finite() || !state.velocity.is_finite() {
                state.tip_pos = rest_tip;
                state.velocity = Vec2::ZERO;
                state.initialized = true;
            }

            let stiffness = sanitize_f32(cfg.stiffness, 90.0).clamp(0.0, 2000.0);
            let damping = sanitize_f32(cfg.damping, 11.0).clamp(0.0, 200.0);
            let gravity = cfg.gravity.sanitize();
            let max_disp = sanitize_f32(cfg.max_displacement, 64.0).clamp(1.0, 1024.0);

            let spring_force = rest_tip.sub(state.tip_pos).scale(stiffness);
            let damp_force = state.velocity.scale(-damping);
            let accel = spring_force.add(damp_force).add(gravity);

            state.velocity = state.velocity.add(accel.scale(dt));
            let speed = state.velocity.length();
            if speed > 4000.0 {
                state.velocity = state.velocity.scale(4000.0 / speed);
            }
            state.tip_pos = state.tip_pos.add(state.velocity.scale(dt));

            // Clamp displacement from rest tip and project onto exact bone radius.
            let disp = state.tip_pos.sub(rest_tip);
            let disp_len = disp.length();
            if disp_len > max_disp {
                state.tip_pos = rest_tip.add(disp.scale(max_disp / disp_len));
            }
            let dir = state.tip_pos.sub(head).normalized_or(Vec2::from_angle(rest_world_rot));
            state.tip_pos = head.add(dir.scale(length));

            let mut local_rot = wrap_angle_rad(dir.angle() - parent_rot);
            if let Some(lim) = self.bones[i].limit {
                local_rot = lim.clamp(local_rot);
            }
            self.bones[i].local_rotation = local_rot;
        }
    }

    fn resolve_chain_indices(&self, bone_ids: &[u32]) -> Result<Vec<usize>, String> {
        let mut indices = Vec::with_capacity(bone_ids.len());
        for &id in bone_ids {
            let Some(idx) = self.bone_index_by_id(id) else {
                return Err(format!("bone {id} not found in skeleton"));
            };
            indices.push(idx);
        }
        Ok(indices)
    }

    fn parent_world_rotation(&self, bone_idx: usize, world: &[BoneWorldTransform]) -> f32 {
        self.bones
            .get(bone_idx)
            .and_then(|b| b.parent)
            .and_then(|pid| self.bone_index_by_id(pid))
            .and_then(|pidx| world.get(pidx))
            .map_or(0.0, |t| t.world_rotation)
    }
}

fn eval_root_bone(bone: &Bone, use_rest: bool) -> BoneWorldTransform {
    let head = if use_rest { bone.rest_local_pos } else { bone.local_pos }.sanitize();
    let rot = wrap_angle_rad(if use_rest { bone.rest_local_rotation } else { bone.local_rotation });
    let len = bone.length.max(1e-4);
    let tail = head.add(Vec2::from_angle(rot).scale(len));
    BoneWorldTransform { bone_id: bone.id, head, tail, world_rotation: rot, length: len }
}

fn eval_child_bone(bone: &Bone, parent: BoneWorldTransform, use_rest: bool) -> BoneWorldTransform {
    let local_p = if use_rest { bone.rest_local_pos } else { bone.local_pos }.sanitize();
    let local_r = if use_rest { bone.rest_local_rotation } else { bone.local_rotation };
    let head = parent.tail.add(local_p.rotate(parent.world_rotation));
    let rot = wrap_angle_rad(parent.world_rotation + local_r);
    let len = bone.length.max(1e-4);
    let tail = head.add(Vec2::from_angle(rot).scale(len));
    BoneWorldTransform { bone_id: bone.id, head, tail, world_rotation: rot, length: len }
}

fn fabrik_backward_pass(pts: &mut [Vec2], lens: &[f32], target: Vec2) {
    let n = lens.len();
    pts[n] = target;
    for i in (0..n).rev() {
        let dir = pts[i].sub(pts[i + 1]).normalized_or(Vec2::new(-1.0, 0.0));
        pts[i] = pts[i + 1].add(dir.scale(lens[i]));
    }
}

fn fabrik_forward_pass(
    pts: &mut [Vec2],
    lens: &[f32],
    indices: &[usize],
    bones: &[Bone],
    origin: Vec2,
    parent_base_rot: f32,
) {
    let n = lens.len();
    pts[0] = origin;
    let mut ref_dir = Vec2::from_angle(parent_base_rot);
    for i in 0..n {
        let dir = pts[i + 1].sub(pts[i]).normalized_or(ref_dir);
        let next_dir = match bones[indices[i]].limit {
            None => dir,
            Some(lim) => {
                let rel = ref_dir.perp_dot(dir).atan2(ref_dir.dot(dir));
                let clamped = lim.clamp(rel);
                if (clamped - rel).abs() <= 1e-6 {
                    dir
                } else {
                    ref_dir.rotate(clamped)
                }
            }
        };
        pts[i + 1] = pts[i].add(next_dir.scale(lens[i]));
        ref_dir = next_dir;
    }
}

/// A 2D cutout or vector mesh vertex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshVertex {
    pub pos: Vec2,
    pub uv: Vec2,
}

/// Single bone influence weight on a vertex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoneWeight {
    pub bone_index: u16,
    pub weight: f32,
}

/// Fixed top-4 bone weights per vertex (zero per-vertex heap allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VertexSkinWeights {
    pub influences: [BoneWeight; 4],
}

/// Optional RGBA texture for PNG cutout character skinning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshTexture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Rigged 2D triangle mesh bound to a [`Skeleton`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SkinnedMesh {
    pub name: String,
    pub rest_vertices: Vec<MeshVertex>,
    pub indices: Vec<[u32; 3]>,
    pub skin_weights: Vec<VertexSkinWeights>,
    pub fill_color: Rgba8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<MeshTexture>,
}

impl SkinnedMesh {
    /// Generate a regular subdividable quad grid (ideal for PNG cutouts or vector character parts).
    pub fn from_grid(
        name: impl Into<String>,
        origin: Vec2,
        size: Vec2,
        cols: u32,
        rows: u32,
        fill_color: Rgba8,
    ) -> Self {
        let cx = cols.clamp(1, 256);
        let ry = rows.clamp(1, 256);
        let vx = (cx + 1) as usize;
        let vy = (ry + 1) as usize;
        let mut rest_vertices = Vec::with_capacity(vx * vy);
        for j in 0..vy {
            let v = (j as f32) / (ry as f32);
            for i in 0..vx {
                let u = (i as f32) / (cx as f32);
                rest_vertices.push(MeshVertex {
                    pos: Vec2::new(origin.x + u * size.x, origin.y + v * size.y),
                    uv: Vec2::new(u, v),
                });
            }
        }
        let mut indices = Vec::with_capacity((cx as usize) * (ry as usize) * 2);
        for j in 0..(ry as usize) {
            for i in 0..(cx as usize) {
                let a = (j * vx + i) as u32;
                let b = a + 1;
                let c = ((j + 1) * vx + i) as u32;
                let d = c + 1;
                indices.push([a, b, d]);
                indices.push([a, d, c]);
            }
        }
        let skin_weights = vec![VertexSkinWeights::default(); rest_vertices.len()];
        Self { name: name.into(), rest_vertices, indices, skin_weights, fill_color, texture: None }
    }
}

/// Automatically bind each vertex in `mesh` to the top-4 nearest bones in `skeleton`'s rest pose
/// using smooth inverse-distance falloff (`1 / (distance + 0.5)^falloff_power`).
pub fn bind_mesh_to_skeleton(mesh: &mut SkinnedMesh, skeleton: &Skeleton, falloff_power: f32) {
    let v_count = mesh.rest_vertices.len();
    mesh.skin_weights.resize(v_count, VertexSkinWeights::default());
    if skeleton.bones.is_empty() || v_count == 0 {
        return;
    }
    let rest_world = skeleton.compute_rest_world_transforms();
    let power = sanitize_f32(falloff_power, 2.0).clamp(0.5, 8.0);

    let compute_vertex = |v: &MeshVertex| -> VertexSkinWeights {
        compute_top4_weights(v.pos, &rest_world, power)
    };

    if v_count >= 1024 {
        mesh.skin_weights
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, slot)| {
                *slot = compute_vertex(&mesh.rest_vertices[idx]);
            });
    } else {
        for (idx, slot) in mesh.skin_weights.iter_mut().enumerate() {
            *slot = compute_vertex(&mesh.rest_vertices[idx]);
        }
    }
}

fn compute_top4_weights(
    pos: Vec2,
    rest_world: &[BoneWorldTransform],
    falloff_power: f32,
) -> VertexSkinWeights {
    let mut best_dist_sq = [f32::INFINITY; 4];
    let mut best_idx = [0u16; 4];
    let mut filled = 0usize;

    for (bi, tr) in rest_world.iter().enumerate() {
        if bi > u16::MAX as usize {
            break;
        }
        let d2 = point_segment_distance_sq(pos, tr.head, tr.tail);
        // Insertion into sorted top-4 smallest distances.
        if filled < 4 || d2 < best_dist_sq[3] {
            let mut slot = filled.min(3);
            if filled < 4 {
                filled += 1;
            }
            while slot > 0 && d2 < best_dist_sq[slot - 1] {
                best_dist_sq[slot] = best_dist_sq[slot - 1];
                best_idx[slot] = best_idx[slot - 1];
                slot -= 1;
            }
            best_dist_sq[slot] = d2;
            best_idx[slot] = bi as u16;
        }
    }

    let mut influences = [BoneWeight::default(); 4];
    let mut sum = 0.0f32;
    for k in 0..filled {
        let dist = best_dist_sq[k].max(0.0).sqrt();
        let w = 1.0 / (dist + 0.5).powf(falloff_power);
        influences[k] = BoneWeight { bone_index: best_idx[k], weight: w };
        sum += w;
    }
    if sum > 1e-8 {
        let inv = 1.0 / sum;
        for inf in &mut influences[..filled] {
            inf.weight *= inv;
        }
    } else if filled > 0 {
        influences[0].weight = 1.0;
    }
    VertexSkinWeights { influences }
}

/// Precomputed per-bone 2D rigid skinning delta from rest pose to current pose.
#[derive(Clone, Copy)]
struct BoneSkinDelta {
    rest_head: Vec2,
    cur_head: Vec2,
    cos_d: f32,
    sin_d: f32,
}

/// Deform `mesh.rest_vertices` into `out_positions` using Linear Blend Skinning (LBS).
/// Zero inner-loop heap allocations; reuses `out_positions` capacity cleanly.
pub fn deform_skinned_mesh(mesh: &SkinnedMesh, skeleton: &Skeleton, out_positions: &mut Vec<Vec2>) {
    let v_count = mesh.rest_vertices.len();
    out_positions.resize(v_count, Vec2::ZERO);
    if v_count == 0 {
        return;
    }
    if skeleton.bones.is_empty() || mesh.skin_weights.len() != v_count {
        for (dst, src) in out_positions.iter_mut().zip(mesh.rest_vertices.iter()) {
            *dst = src.pos;
        }
        return;
    }

    let rest = skeleton.compute_rest_world_transforms();
    let cur = skeleton.compute_world_transforms();
    let mut deltas = Vec::with_capacity(rest.len());
    for (r, c) in rest.iter().zip(cur.iter()) {
        let dr = wrap_angle_rad(c.world_rotation - r.world_rotation);
        let (sin_d, cos_d) = dr.sin_cos();
        deltas.push(BoneSkinDelta { rest_head: r.head, cur_head: c.head, cos_d, sin_d });
    }

    let deform_one = |v: &MeshVertex, sw: &VertexSkinWeights| -> Vec2 {
        let mut acc = Vec2::ZERO;
        let mut w_sum = 0.0f32;
        for inf in sw.influences {
            if inf.weight <= 0.0 {
                continue;
            }
            if let Some(d) = deltas.get(inf.bone_index as usize) {
                let rel = v.pos.sub(d.rest_head);
                let rot = Vec2::new(
                    rel.x * d.cos_d - rel.y * d.sin_d,
                    rel.x * d.sin_d + rel.y * d.cos_d,
                );
                let world_pt = d.cur_head.add(rot);
                acc = acc.add(world_pt.scale(inf.weight));
                w_sum += inf.weight;
            }
        }
        if w_sum > 1e-6 { acc.scale(1.0 / w_sum) } else { v.pos }
    };

    if v_count >= 2048 {
        out_positions
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                *dst = deform_one(&mesh.rest_vertices[i], &mesh.skin_weights[i]);
            });
    } else {
        for i in 0..v_count {
            out_positions[i] = deform_one(&mesh.rest_vertices[i], &mesh.skin_weights[i]);
        }
    }
}

/// Rasterize a deformed [`SkinnedMesh`] into an RGBA8 buffer via barycentric triangle interpolation.
pub fn rasterize_skinned_mesh_rgba(
    buf: &mut [u8],
    width: u32,
    height: u32,
    scale: Vec2,
    mesh: &SkinnedMesh,
    deformed: &[Vec2],
) {
    if width == 0 || height == 0 || deformed.len() != mesh.rest_vertices.len() {
        return;
    }
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if buf.len() < expected {
        return;
    }
    for &[i0, i1, i2] in &mesh.indices {
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (deformed.get(i0 as usize), deformed.get(i1 as usize), deformed.get(i2 as usize))
        else {
            continue;
        };
        let v0 = Vec2::new(p0.x * scale.x, p0.y * scale.y);
        let v1 = Vec2::new(p1.x * scale.x, p1.y * scale.y);
        let v2 = Vec2::new(p2.x * scale.x, p2.y * scale.y);
        let uvs = [
            mesh.rest_vertices[i0 as usize].uv,
            mesh.rest_vertices[i1 as usize].uv,
            mesh.rest_vertices[i2 as usize].uv,
        ];
        rasterize_triangle(buf, width, height, [v0, v1, v2], uvs, mesh.fill_color, mesh.texture.as_ref());
    }
}

fn rasterize_triangle(
    buf: &mut [u8],
    width: u32,
    height: u32,
    pts: [Vec2; 3],
    uvs: [Vec2; 3],
    fill_color: Rgba8,
    texture: Option<&MeshTexture>,
) {
    let [v0, v1, v2] = pts;
    let area = (v1.x - v0.x) * (v2.y - v0.y) - (v2.x - v0.x) * (v1.y - v0.y);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;
    let min_x = v0.x.min(v1.x).min(v2.x).floor().max(0.0) as u32;
    let max_x = v0.x.max(v1.x).max(v2.x).ceil().min((width.saturating_sub(1)) as f32) as u32;
    let min_y = v0.y.min(v1.y).min(v2.y).floor().max(0.0) as u32;
    let max_y = v0.y.max(v1.y).max(v2.y).ceil().min((height.saturating_sub(1)) as f32) as u32;
    if min_x > max_x || min_y > max_y {
        return;
    }

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row = (y as usize) * (width as usize);
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = ((v1.x - px) * (v2.y - py) - (v2.x - px) * (v1.y - py)) * inv_area;
            let w1 = ((v2.x - px) * (v0.y - py) - (v0.x - px) * (v2.y - py)) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }
            let src = match texture {
                Some(tex) => {
                    let u = (w0 * uvs[0].x + w1 * uvs[1].x + w2 * uvs[2].x).clamp(0.0, 1.0);
                    let v = (w0 * uvs[0].y + w1 * uvs[1].y + w2 * uvs[2].y).clamp(0.0, 1.0);
                    sample_mesh_texture(tex, u, v, fill_color)
                }
                None => fill_color,
            };
            let idx = (row + x as usize) * 4;
            blend_over_pixel(&mut buf[idx..idx + 4], src);
        }
    }
}

fn sample_mesh_texture(tex: &MeshTexture, u: f32, v: f32, tint: Rgba8) -> Rgba8 {
    if tex.width == 0 || tex.height == 0 {
        return tint;
    }
    let expected = (tex.width as usize).saturating_mul(tex.height as usize).saturating_mul(4);
    if tex.pixels.len() < expected {
        return tint;
    }
    let tx = ((u * (tex.width.saturating_sub(1) as f32)).round() as u32).min(tex.width - 1);
    let ty = ((v * (tex.height.saturating_sub(1) as f32)).round() as u32).min(tex.height - 1);
    let si = ((ty as usize) * (tex.width as usize) + (tx as usize)) * 4;
    Rgba8::new(
        f32_to_u8(f32::from(tex.pixels[si]) * (f32::from(tint.r) / 255.0)),
        f32_to_u8(f32::from(tex.pixels[si + 1]) * (f32::from(tint.g) / 255.0)),
        f32_to_u8(f32::from(tex.pixels[si + 2]) * (f32::from(tint.b) / 255.0)),
        f32_to_u8(f32::from(tex.pixels[si + 3]) * (f32::from(tint.a) / 255.0)),
    )
}
