//! BVH-accelerated clay sculpting engine with 7 studio brushes, live X/Y/Z symmetry,
//! raycast surface picking, and compact delta-snapshot Undo/Redo.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::math::{Aabb, Ray, Vec3, clamp01, finite_or, intersect_ray_triangle, smoothstep};
use crate::mesh::{MeshAdjacency, PolyMesh};

const LEAF_CAPACITY: usize = 24;
const MAX_HISTORY_SNAPSHOTS: usize = 48;

/// Available clay sculpting brush types.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SculptBrushKind {
    Grab,
    #[default]
    Inflate,
    ClayStrips,
    Smooth,
    Crease,
    Pinch,
    Flatten,
}

impl SculptBrushKind {
    pub const ALL: [Self; 7] = [
        Self::Grab,
        Self::Inflate,
        Self::ClayStrips,
        Self::Smooth,
        Self::Crease,
        Self::Pinch,
        Self::Flatten,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Grab => "Grab",
            Self::Inflate => "Inflate",
            Self::ClayStrips => "Clay Strips",
            Self::Smooth => "Smooth",
            Self::Crease => "Crease",
            Self::Pinch => "Pinch",
            Self::Flatten => "Flatten",
        }
    }

    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Grab => "G",
            Self::Inflate => "I",
            Self::ClayStrips => "B",
            Self::Smooth => "S",
            Self::Crease => "C",
            Self::Pinch => "P",
            Self::Flatten => "T",
        }
    }

    pub const fn tooltip(self) -> &'static str {
        match self {
            Self::Grab => "Pull and reshape clay along the drag vector",
            Self::Inflate => "Expand or push surface outward along vertex normals",
            Self::ClayStrips => "Layer sculptural clay ribbons with subtle plane leveling",
            Self::Smooth => "Relax surface ripples via Laplacian neighbor averaging",
            Self::Crease => "Pinch inward and carve crisp sculptural folds",
            Self::Pinch => "Draw surrounding geometry tightly toward the brush center",
            Self::Flatten => "Level sculpted peaks smoothly onto the local average plane",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "grab" => Some(Self::Grab),
            "inflate" => Some(Self::Inflate),
            "claystrips" | "clay_strips" | "clay" => Some(Self::ClayStrips),
            "smooth" => Some(Self::Smooth),
            "crease" => Some(Self::Crease),
            "pinch" => Some(Self::Pinch),
            "flatten" => Some(Self::Flatten),
            _ => None,
        }
    }
}

/// Radial falloff curve for brush influence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BrushFalloff {
    #[default]
    Smooth,
    Linear,
    Sharp,
    Clay,
}

impl BrushFalloff {
    #[inline]
    pub fn evaluate(self, dist: f32, radius: f32) -> f32 {
        if radius <= 1e-6 || dist >= radius {
            return 0.0;
        }
        let t = clamp01(1.0 - dist / radius);
        match self {
            Self::Smooth => smoothstep(0.0, 1.0, t),
            Self::Linear => t,
            Self::Sharp => t * t * t,
            Self::Clay => {
                let s = smoothstep(0.0, 0.75, t);
                s * s
            }
        }
    }
}

/// Live mirror symmetry flags across X, Y, and Z axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryAxes {
    pub x: bool,
    pub y: bool,
    pub z: bool,
}

impl SymmetryAxes {
    /// Generate the unique axis-mirror sign multipliers for enabled symmetry planes.
    pub fn mirror_signs(self) -> Vec<Vec3> {
        let xs: &[f32] = if self.x { &[1.0, -1.0] } else { &[1.0] };
        let ys: &[f32] = if self.y { &[1.0, -1.0] } else { &[1.0] };
        let zs: &[f32] = if self.z { &[1.0, -1.0] } else { &[1.0] };
        let mut out = Vec::with_capacity(xs.len() * ys.len() * zs.len());
        for &sx in xs {
            for &sy in ys {
                for &sz in zs {
                    out.push(Vec3::new(sx, sy, sz));
                }
            }
        }
        out
    }
}

/// Active sculpt brush parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SculptSettings {
    pub brush: SculptBrushKind,
    pub radius: f32,
    pub strength: f32,
    pub invert: bool,
    pub falloff: BrushFalloff,
    pub symmetry: SymmetryAxes,
}

impl Default for SculptSettings {
    fn default() -> Self {
        Self {
            brush: SculptBrushKind::ClayStrips,
            radius: 0.42,
            strength: 0.35,
            invert: false,
            falloff: BrushFalloff::Smooth,
            symmetry: SymmetryAxes { x: true, y: false, z: false },
        }
    }
}

/// A single sculpt brush dab in object-local coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SculptStrokeDab {
    pub center: Vec3,
    pub normal: Vec3,
    pub delta: Vec3,
}

/// Result of a raycast hit against a mesh surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SculptHit {
    pub position: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub face_index: usize,
}

/// Compact delta snapshot for fast Undo/Redo of sculpt strokes.
#[derive(Clone, Debug, Default)]
pub struct SculptDeltaSnapshot {
    pub object_id: u64,
    pub label: String,
    pub entries: Vec<(u32, Vec3, Vec3)>,
}

/// Bounded undo/redo stack for clay sculpting strokes.
#[derive(Clone, Debug, Default)]
pub struct SculptHistory {
    undo_stack: Vec<SculptDeltaSnapshot>,
    redo_stack: Vec<SculptDeltaSnapshot>,
}

impl SculptHistory {
    pub fn push(&mut self, snapshot: SculptDeltaSnapshot) {
        if snapshot.entries.is_empty() {
            return;
        }
        self.redo_stack.clear();
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > MAX_HISTORY_SNAPSHOTS {
            self.undo_stack.remove(0);
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_count(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Pop the most recent stroke and restore previous vertex positions on `mesh`.
    pub fn undo(&mut self, object_id: u64, mesh: &mut PolyMesh) -> bool {
        let Some(last) = self.undo_stack.last() else { return false };
        if last.object_id != object_id {
            return false;
        }
        let Some(snap) = self.undo_stack.pop() else { return false };
        for &(vi, old_pos, _) in &snap.entries {
            if let Some(v) = mesh.vertices.get_mut(vi as usize) {
                v.position = old_pos;
            }
        }
        mesh.recompute_smooth_normals();
        self.redo_stack.push(snap);
        true
    }

    /// Re-apply the most recently undone stroke onto `mesh`.
    pub fn redo(&mut self, object_id: u64, mesh: &mut PolyMesh) -> bool {
        let Some(last) = self.redo_stack.last() else { return false };
        if last.object_id != object_id {
            return false;
        }
        let Some(snap) = self.redo_stack.pop() else { return false };
        for &(vi, _, new_pos) in &snap.entries {
            if let Some(v) = mesh.vertices.get_mut(vi as usize) {
                v.position = new_pos;
            }
        }
        mesh.recompute_smooth_normals();
        self.undo_stack.push(snap);
        true
    }
}

#[derive(Clone, Debug)]
struct BvhNode {
    bounds: Aabb,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

impl BvhNode {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.count > 0
    }
}

/// Lightweight AABB Bounding Volume Hierarchy accelerating sphere brush queries
/// and incremental refits for 60fps sculpting on weak laptops.
#[derive(Clone, Debug, Default)]
pub struct SculptBvh {
    nodes: Vec<BvhNode>,
    indices: Vec<u32>,
}

impl SculptBvh {
    /// Build a balanced midpoint-split AABB BVH over all mesh vertices.
    pub fn build(mesh: &PolyMesh) -> Self {
        if mesh.vertices.is_empty() {
            return Self::default();
        }
        let mut indices: Vec<u32> = (0..mesh.vertices.len() as u32).collect();
        let mut nodes = Vec::with_capacity(mesh.vertices.len() / (LEAF_CAPACITY / 2) + 2);
        build_bvh_recursive(mesh, &mut indices, 0, mesh.vertices.len(), &mut nodes);
        Self { nodes, indices }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Refit all AABB bounds bottom-up after vertices moved during a stroke.
    pub fn refit(&mut self, mesh: &PolyMesh) {
        for i in (0..self.nodes.len()).rev() {
            let node = self.nodes[i].clone();
            if node.is_leaf() {
                let mut bounds = Aabb::EMPTY;
                let s = node.start as usize;
                let e = (s + node.count as usize).min(self.indices.len());
                for &vi in &self.indices[s..e] {
                    if let Some(v) = mesh.vertices.get(vi as usize) {
                        bounds.expand_point(v.position);
                    }
                }
                self.nodes[i].bounds = bounds;
            } else {
                let lb = self.nodes[node.left as usize].bounds;
                let rb = self.nodes[node.right as usize].bounds;
                self.nodes[i].bounds = lb.union(&rb);
            }
        }
    }

    /// Collect indices of all vertices inside the sphere `(center, radius)` into `out`.
    pub fn query_sphere(&self, mesh: &PolyMesh, center: Vec3, radius: f32, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() || radius <= 0.0 || !radius.is_finite() {
            return;
        }
        let r2 = radius * radius;
        let mut stack = Vec::with_capacity(32);
        stack.push(0usize);

        while let Some(ni) = stack.pop() {
            let Some(node) = self.nodes.get(ni) else { continue };
            if !node.bounds.intersects_sphere(center, radius) {
                continue;
            }
            if node.is_leaf() {
                let s = node.start as usize;
                let e = (s + node.count as usize).min(self.indices.len());
                for &vi in &self.indices[s..e] {
                    if let Some(v) = mesh.vertices.get(vi as usize)
                        && v.position.distance_sq(center) <= r2
                    {
                        out.push(vi);
                    }
                }
            } else {
                stack.push(node.left as usize);
                stack.push(node.right as usize);
            }
        }
    }
}

fn build_bvh_recursive(
    mesh: &PolyMesh,
    indices: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bounds = Aabb::EMPTY;
    for &vi in &indices[start..end] {
        if let Some(v) = mesh.vertices.get(vi as usize) {
            bounds.expand_point(v.position);
        }
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;
    if count <= LEAF_CAPACITY {
        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            start: start as u32,
            count: count as u32,
        });
        return node_idx;
    }

    let axis = bounds.longest_axis();
    let mid = start + count / 2;
    indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        let pa = mesh.vertices[a as usize].position.axis(axis);
        let pb = mesh.vertices[b as usize].position.axis(axis);
        pa.total_cmp(&pb)
    });

    nodes.push(BvhNode { bounds, left: 0, right: 0, start: 0, count: 0 });
    let left = build_bvh_recursive(mesh, indices, start, mid, nodes);
    let right = build_bvh_recursive(mesh, indices, mid, end, nodes);
    nodes[node_idx as usize].left = left;
    nodes[node_idx as usize].right = right;
    node_idx
}

/// Raycast an object-local ray against a mesh, pruned by overall AABB.
pub fn raycast_mesh(mesh: &PolyMesh, ray: Ray) -> Option<SculptHit> {
    let bounds = mesh.bounding_box();
    bounds.intersect_ray(ray, f32::INFINITY)?;

    let mut best: Option<SculptHit> = None;
    let mut best_t = f32::INFINITY;

    for (fi, face) in mesh.faces.iter().enumerate() {
        if face.len() < 3 {
            continue;
        }
        let Some(v0) = mesh.vertices.get(face[0] as usize) else { continue };
        for i in 1..(face.len() - 1) {
            let (Some(v1), Some(v2)) = (mesh.vertices.get(face[i] as usize), mesh.vertices.get(face[i + 1] as usize))
            else {
                continue;
            };
            if let Some((t, u, v)) = intersect_ray_triangle(ray, v0.position, v1.position, v2.position)
                && t < best_t
            {
                best_t = t;
                let w = 1.0 - u - v;
                let n = v0.normal.scale(w).add(v1.normal.scale(u)).add(v2.normal.scale(v)).normalized_or(Vec3::Y);
                best = Some(SculptHit { position: ray.at(t), normal: n, distance: t, face_index: fi });
            }
        }
    }
    best
}

/// Apply one clay sculpt stroke dab (including all enabled X/Y/Z symmetry mirrors),
/// refitting the BVH and returning a compact undo delta snapshot.
pub fn apply_sculpt_dab(
    object_id: u64,
    mesh: &mut PolyMesh,
    bvh: &mut SculptBvh,
    adjacency: &MeshAdjacency,
    settings: &SculptSettings,
    dab: &SculptStrokeDab,
) -> SculptDeltaSnapshot {
    let radius = finite_or(settings.radius, 0.4).abs().max(0.01);
    let raw_strength = finite_or(settings.strength, 0.35).clamp(0.01, 2.0);
    let sign = if settings.invert { -1.0 } else { 1.0 };
    let strength = raw_strength * sign;

    let mut modified: HashMap<u32, Vec3> = HashMap::new();
    let mut query_buf: Vec<u32> = Vec::with_capacity(128);
    let mirrors = settings.symmetry.mirror_signs();

    for m in mirrors {
        let m_center = dab.center.mul(m);
        let m_normal = dab.normal.mul(m).normalized_or(Vec3::Y);
        let m_delta = dab.delta.mul(m);

        bvh.query_sphere(mesh, m_center, radius, &mut query_buf);
        if query_buf.is_empty() {
            continue;
        }

        // Snapshot original positions before mutating this mirror pass (O(1) per vertex).
        for &vi in &query_buf {
            if let Some(v) = mesh.vertices.get(vi as usize) {
                modified.entry(vi).or_insert(v.position);
            }
        }

        let (avg_pos, avg_norm) = compute_local_plane(mesh, &query_buf, m_normal);
        let ctx = BrushEvalContext {
            brush: settings.brush,
            falloff: settings.falloff,
            center: m_center,
            delta: m_delta,
            radius,
            strength,
            avg_pos,
            avg_norm,
        };

        let mut next_positions = Vec::with_capacity(query_buf.len());
        for &vi in &query_buf {
            let new_p = evaluate_brush_vertex(mesh, adjacency, vi, &ctx);
            next_positions.push(new_p);
        }

        for (&vi, new_p) in query_buf.iter().zip(next_positions.into_iter()) {
            if let Some(v) = mesh.vertices.get_mut(vi as usize) {
                v.position = new_p.sanitize();
            }
        }
    }

    if !modified.is_empty() {
        bvh.refit(mesh);
        recompute_local_smooth_normals(mesh, adjacency, &modified);
    }

    let entries = modified
        .into_iter()
        .filter_map(|(vi, old_p)| {
            let new_p = mesh.vertices.get(vi as usize)?.position;
            (old_p.distance_sq(new_p) > 1e-12).then_some((vi, old_p, new_p))
        })
        .collect();

    SculptDeltaSnapshot {
        object_id,
        label: format!("Sculpt {}", settings.brush.label()),
        entries,
    }
}

/// Recompute area-weighted smooth vertex normals strictly for the 1-ring neighborhood
/// of sculpted vertices (`modified`), avoiding full-mesh scans on 10k+ triangle meshes.
fn recompute_local_smooth_normals(mesh: &mut PolyMesh, adj: &MeshAdjacency, modified: &HashMap<u32, Vec3>) {
    let mut dirty_verts: HashSet<u32> = HashSet::with_capacity(modified.len() * 3);
    for &vi in modified.keys() {
        dirty_verts.insert(vi);
        if let Some(nbs) = adj.vertex_neighbors.get(vi as usize) {
            for &nb in nbs {
                dirty_verts.insert(nb);
            }
        }
    }

    for vi in dirty_verts {
        let Some(inc_faces) = adj.vertex_faces.get(vi as usize) else { continue };
        let mut accum = Vec3::ZERO;
        for &fi in inc_faces {
            let Some(face) = mesh.faces.get(fi) else { continue };
            if face.len() < 3 {
                continue;
            }
            let Some(v0) = mesh.vertices.get(face[0] as usize).map(|v| v.position) else { continue };
            for i in 1..(face.len() - 1) {
                let (Some(v1), Some(v2)) = (
                    mesh.vertices.get(face[i] as usize).map(|v| v.position),
                    mesh.vertices.get(face[i + 1] as usize).map(|v| v.position),
                ) else {
                    continue;
                };
                let area_n = v1.sub(v0).cross(v2.sub(v0));
                if area_n.is_finite() {
                    accum = accum.add(area_n);
                }
            }
        }
        if let Some(v) = mesh.vertices.get_mut(vi as usize) {
            v.normal = accum.normalized_or(v.normal.normalized_or(Vec3::Y));
        }
    }
}

struct BrushEvalContext {
    brush: SculptBrushKind,
    falloff: BrushFalloff,
    center: Vec3,
    delta: Vec3,
    radius: f32,
    strength: f32,
    avg_pos: Vec3,
    avg_norm: Vec3,
}

fn compute_local_plane(mesh: &PolyMesh, indices: &[u32], fallback_normal: Vec3) -> (Vec3, Vec3) {
    let mut sum_p = Vec3::ZERO;
    let mut sum_n = Vec3::ZERO;
    let mut count = 0u32;
    for &vi in indices {
        if let Some(v) = mesh.vertices.get(vi as usize) {
            sum_p = sum_p.add(v.position);
            sum_n = sum_n.add(v.normal);
            count += 1;
        }
    }
    if count == 0 {
        return (Vec3::ZERO, fallback_normal);
    }
    let inv = 1.0 / count as f32;
    (sum_p.scale(inv), sum_n.normalized_or(fallback_normal))
}

fn evaluate_brush_vertex(mesh: &PolyMesh, adj: &MeshAdjacency, vi: u32, ctx: &BrushEvalContext) -> Vec3 {
    let Some(v) = mesh.vertices.get(vi as usize) else {
        return Vec3::ZERO;
    };
    let dist = v.position.distance(ctx.center);
    let w = ctx.falloff.evaluate(dist, ctx.radius);
    if w <= 0.0 {
        return v.position;
    }

    let disp_scale = ctx.radius * 0.28 * ctx.strength * w;
    match ctx.brush {
        SculptBrushKind::Grab => v.position.add(ctx.delta.scale(w * ctx.strength.abs().clamp(0.1, 1.5))),
        SculptBrushKind::Inflate => v.position.add(v.normal.normalized_or(ctx.avg_norm).scale(disp_scale)),
        SculptBrushKind::ClayStrips => {
            let plane_dist = v.position.sub(ctx.avg_pos).dot(ctx.avg_norm);
            let leveled = v.position.sub(ctx.avg_norm.scale(plane_dist * 0.35 * w));
            leveled.add(ctx.avg_norm.scale(disp_scale * 0.9))
        }
        SculptBrushKind::Smooth => {
            let Some(nbs) = adj.vertex_neighbors.get(vi as usize) else { return v.position };
            if nbs.is_empty() {
                return v.position;
            }
            let mut mean = Vec3::ZERO;
            let mut cnt = 0u32;
            for &nb in nbs {
                if let Some(vn) = mesh.vertices.get(nb as usize) {
                    mean = mean.add(vn.position);
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return v.position;
            }
            let target = mean.scale(1.0 / cnt as f32);
            let factor = clamp01(ctx.strength.abs() * w * 0.65);
            v.position.lerp(target, factor)
        }
        SculptBrushKind::Crease => {
            let to_center = ctx.center.sub(v.position);
            let pinch = to_center.scale(clamp01(ctx.strength.abs() * w * 0.35));
            let carve = ctx.avg_norm.scale(-disp_scale * 0.85);
            v.position.add(pinch).add(carve)
        }
        SculptBrushKind::Pinch => {
            let to_center = ctx.center.sub(v.position);
            let factor = (ctx.strength * w * 0.45).clamp(-0.6, 0.6);
            v.position.add(to_center.scale(factor))
        }
        SculptBrushKind::Flatten => {
            let plane_dist = v.position.sub(ctx.avg_pos).dot(ctx.avg_norm);
            let factor = clamp01(ctx.strength.abs() * w * 0.75);
            v.position.sub(ctx.avg_norm.scale(plane_dist * factor))
        }
    }
}
