//! Featherweight indexed polygonal mesh engine, procedural 3D primitives,
//! Catmull-Clark subdivision surfaces, and non-destructive modeling operations.

use std::collections::{BTreeSet, HashMap};
use std::f32::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use crate::math::{Aabb, EPSILON, Transform3D, Vec2, Vec3, clamp01, finite_or};

/// Maximum vertex count allowed for automatic subdivision safety on modest laptops.
pub const MAX_SUBDIVIDE_VERTICES: usize = 250_000;

/// Single mesh vertex with position, normal, UV, and linear RGBA vertex color.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    pub color: [f32; 4],
}

impl Default for Vertex {
    fn default() -> Self {
        Self::new(Vec3::ZERO, Vec3::Y, Vec2::ZERO)
    }
}

impl Vertex {
    #[inline]
    pub const fn new(position: Vec3, normal: Vec3, uv: Vec2) -> Self {
        Self { position, normal, uv, color: [1.0, 1.0, 1.0, 1.0] }
    }
}

/// Canonical undirected edge key `(min(a, b), max(a, b))`.
#[inline]
pub fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Topological adjacency tables built from an indexed [`PolyMesh`].
#[derive(Clone, Debug, Default)]
pub struct MeshAdjacency {
    pub vertex_faces: Vec<Vec<usize>>,
    pub vertex_neighbors: Vec<Vec<u32>>,
    pub edge_faces: HashMap<(u32, u32), Vec<usize>>,
}

/// Indexed polygonal 3D mesh supporting triangles, quads, and arbitrary n-gons.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PolyMesh {
    pub vertices: Vec<Vertex>,
    pub faces: Vec<Vec<u32>>,
}

/// Supported procedural 3D primitives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum PrimitiveKind {
    Box {
        #[serde(default = "default_box_size")]
        size: [f32; 3],
    },
    Icosphere {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_ico_subdiv")]
        subdivisions: u32,
    },
    UvSphere {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default = "default_rings")]
        rings: u32,
    },
    Cylinder {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_height")]
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    Torus {
        #[serde(default = "default_torus_major")]
        major_radius: f32,
        #[serde(default = "default_torus_minor")]
        minor_radius: f32,
        #[serde(default = "default_torus_major_seg")]
        major_segments: u32,
        #[serde(default = "default_torus_minor_seg")]
        minor_segments: u32,
    },
    Plane {
        #[serde(default = "default_height")]
        width: f32,
        #[serde(default = "default_height")]
        depth: f32,
        #[serde(default = "default_plane_subdiv")]
        subdivisions: u32,
    },
    Cone {
        #[serde(default = "default_radius")]
        radius: f32,
        #[serde(default = "default_height")]
        height: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    ExtrudedText3D {
        #[serde(default = "default_text")]
        text: String,
        #[serde(default = "default_text_depth")]
        depth: f32,
        #[serde(default = "default_text_size")]
        size: f32,
    },
}

fn default_box_size() -> [f32; 3] {
    [1.6, 1.6, 1.6]
}
fn default_radius() -> f32 {
    1.0
}
fn default_ico_subdiv() -> u32 {
    2
}
fn default_segments() -> u32 {
    24
}
fn default_rings() -> u32 {
    16
}
fn default_height() -> f32 {
    2.0
}
fn default_torus_major() -> f32 {
    1.1
}
fn default_torus_minor() -> f32 {
    0.36
}
fn default_torus_major_seg() -> u32 {
    28
}
fn default_torus_minor_seg() -> u32 {
    14
}
fn default_plane_subdiv() -> u32 {
    4
}
fn default_text() -> String {
    "COCUT".to_string()
}
fn default_text_depth() -> f32 {
    0.35
}
fn default_text_size() -> f32 {
    1.0
}

impl PrimitiveKind {
    /// Build a default primitive from a case-insensitive short name.
    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug.trim().to_ascii_lowercase().as_str() {
            "box" | "cube" => Some(Self::Box { size: default_box_size() }),
            "icosphere" | "ico" => Some(Self::Icosphere { radius: default_radius(), subdivisions: default_ico_subdiv() }),
            "uvsphere" | "uv_sphere" | "sphere" => Some(Self::UvSphere {
                radius: default_radius(),
                segments: default_segments(),
                rings: default_rings(),
            }),
            "cylinder" => Some(Self::Cylinder {
                radius: default_radius(),
                height: default_height(),
                segments: default_segments(),
            }),
            "torus" | "donut" => Some(Self::Torus {
                major_radius: default_torus_major(),
                minor_radius: default_torus_minor(),
                major_segments: default_torus_major_seg(),
                minor_segments: default_torus_minor_seg(),
            }),
            "plane" | "grid" => Some(Self::Plane {
                width: default_height(),
                depth: default_height(),
                subdivisions: default_plane_subdiv(),
            }),
            "cone" => Some(Self::Cone {
                radius: default_radius(),
                height: default_height(),
                segments: default_segments(),
            }),
            "extrudedtext3d" | "text3d" | "text" => Some(Self::ExtrudedText3D {
                text: default_text(),
                depth: default_text_depth(),
                size: default_text_size(),
            }),
            _ => None,
        }
    }

    /// Display name shown in the Outliner and creation menu.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Box { .. } => "Box",
            Self::Icosphere { .. } => "Icosphere",
            Self::UvSphere { .. } => "UV Sphere",
            Self::Cylinder { .. } => "Cylinder",
            Self::Torus { .. } => "Torus",
            Self::Plane { .. } => "Plane",
            Self::Cone { .. } => "Cone",
            Self::ExtrudedText3D { .. } => "Extruded Text 3D",
        }
    }
}

/// Modeling operations that mutate a [`PolyMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum ModelingOp {
    Extrude {
        #[serde(default)]
        face_indices: Vec<usize>,
        #[serde(default = "default_extrude_dist")]
        distance: f32,
    },
    Inset {
        #[serde(default)]
        face_indices: Vec<usize>,
        #[serde(default = "default_inset_amount")]
        amount: f32,
        #[serde(default)]
        depth: f32,
    },
    Bevel {
        #[serde(default = "default_bevel_amount")]
        amount: f32,
        #[serde(default = "default_bevel_segments")]
        segments: u32,
    },
    LoopCut {
        #[serde(default)]
        axis: u8,
        #[serde(default)]
        position: f32,
    },
    CatmullClarkSubdivide {
        #[serde(default = "default_subdiv_iters")]
        iterations: u32,
    },
    SmoothNormals,
    Triangulate,
    Transform {
        transform: Transform3D,
    },
}

fn default_extrude_dist() -> f32 {
    0.25
}
fn default_inset_amount() -> f32 {
    0.25
}
fn default_bevel_amount() -> f32 {
    0.12
}
fn default_bevel_segments() -> u32 {
    1
}
fn default_subdiv_iters() -> u32 {
    1
}

impl PolyMesh {
    /// Create a primitive mesh from its descriptor.
    pub fn from_primitive(kind: &PrimitiveKind) -> Self {
        match kind {
            PrimitiveKind::Box { size } => build_box(*size),
            PrimitiveKind::Icosphere { radius, subdivisions } => build_icosphere(*radius, *subdivisions),
            PrimitiveKind::UvSphere { radius, segments, rings } => build_uv_sphere(*radius, *segments, *rings),
            PrimitiveKind::Cylinder { radius, height, segments } => build_cylinder(*radius, *height, *segments),
            PrimitiveKind::Torus { major_radius, minor_radius, major_segments, minor_segments } => {
                build_torus(*major_radius, *minor_radius, *major_segments, *minor_segments)
            }
            PrimitiveKind::Plane { width, depth, subdivisions } => build_plane(*width, *depth, *subdivisions),
            PrimitiveKind::Cone { radius, height, segments } => build_cone(*radius, *height, *segments),
            PrimitiveKind::ExtrudedText3D { text, depth, size } => build_extruded_text(text, *depth, *size),
        }
    }

    /// Number of triangles after fan triangulation.
    pub fn triangle_count(&self) -> usize {
        self.faces.iter().map(|f| f.len().saturating_sub(2)).sum()
    }

    /// Number of quad faces (`face.len() == 4`).
    pub fn quad_count(&self) -> usize {
        self.faces.iter().filter(|f| f.len() == 4).count()
    }

    /// Axis-aligned bounding box of all vertices.
    pub fn bounding_box(&self) -> Aabb {
        let mut aabb = Aabb::EMPTY;
        for v in &self.vertices {
            aabb.expand_point(v.position);
        }
        aabb
    }

    /// Build vertex-face, vertex-neighbor, and undirected edge-face adjacency tables.
    pub fn build_adjacency(&self) -> MeshAdjacency {
        let v_count = self.vertices.len();
        let mut vertex_faces = vec![Vec::new(); v_count];
        let mut vertex_neighbors: Vec<Vec<u32>> = vec![Vec::new(); v_count];
        let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(self.faces.len() * 2);

        for (fi, face) in self.faces.iter().enumerate() {
            let n = face.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let a = face[i];
                let b = face[(i + 1) % n];
                let ai = a as usize;
                let bi = b as usize;
                if ai >= v_count || bi >= v_count || a == b {
                    continue;
                }
                vertex_faces[ai].push(fi);
                if !vertex_neighbors[ai].contains(&b) {
                    vertex_neighbors[ai].push(b);
                }
                if !vertex_neighbors[bi].contains(&a) {
                    vertex_neighbors[bi].push(a);
                }
                edge_faces.entry(edge_key(a, b)).or_default().push(fi);
            }
        }

        MeshAdjacency { vertex_faces, vertex_neighbors, edge_faces }
    }

    /// Compute Euler characteristic `V - E + F` over active referenced vertices and undirected edges.
    pub fn euler_characteristic(&self) -> i64 {
        let adj = self.build_adjacency();
        let v = self.vertices.len() as i64;
        let e = adj.edge_faces.len() as i64;
        let f = self.faces.len() as i64;
        v - e + f
    }

    /// True if every undirected edge is shared by exactly 2 faces (closed 2-manifold).
    pub fn is_manifold_closed(&self) -> bool {
        let adj = self.build_adjacency();
        !adj.edge_faces.is_empty() && adj.edge_faces.values().all(|fs| fs.len() == 2)
    }

    /// Fan-triangulate all polygonal faces into `[u32; 3]` index triples.
    pub fn triangulated_indices(&self) -> Vec<[u32; 3]> {
        let mut tris = Vec::with_capacity(self.triangle_count());
        let v_count = self.vertices.len() as u32;
        for face in &self.faces {
            if face.len() < 3 {
                continue;
            }
            let a = face[0];
            if a >= v_count {
                continue;
            }
            for i in 1..(face.len() - 1) {
                let b = face[i];
                let c = face[i + 1];
                if b < v_count && c < v_count && a != b && b != c && c != a {
                    tris.push([a, b, c]);
                }
            }
        }
        tris
    }

    /// Compute centroid and outward unit normal of a face.
    pub fn face_centroid_and_normal(&self, face: &[u32]) -> (Vec3, Vec3) {
        if face.len() < 3 {
            return (Vec3::ZERO, Vec3::Y);
        }
        let mut center = Vec3::ZERO;
        let mut valid = 0u32;
        for &idx in face {
            if let Some(v) = self.vertices.get(idx as usize) {
                center = center.add(v.position);
                valid += 1;
            }
        }
        if valid == 0 {
            return (Vec3::ZERO, Vec3::Y);
        }
        center = center.scale(1.0 / valid as f32);

        // Newell's method handles non-planar quads and n-gons cleanly.
        let mut n = Vec3::ZERO;
        for i in 0..face.len() {
            let Some(curr) = self.vertices.get(face[i] as usize) else { continue };
            let Some(next) = self.vertices.get(face[(i + 1) % face.len()] as usize) else { continue };
            let p = curr.position;
            let q = next.position;
            n.x += (p.y - q.y) * (p.z + q.z);
            n.y += (p.z - q.z) * (p.x + q.x);
            n.z += (p.x - q.x) * (p.y + q.y);
        }
        (center, n.normalized_or(Vec3::Y))
    }

    /// Recompute area-weighted smooth vertex normals.
    pub fn recompute_smooth_normals(&mut self) {
        let mut accum = vec![Vec3::ZERO; self.vertices.len()];
        for face in &self.faces {
            if face.len() < 3 {
                continue;
            }
            let Some(v0) = self.vertices.get(face[0] as usize).map(|v| v.position) else { continue };
            for i in 1..(face.len() - 1) {
                let i1 = face[i] as usize;
                let i2 = face[i + 1] as usize;
                let (Some(v1), Some(v2)) = (self.vertices.get(i1), self.vertices.get(i2)) else { continue };
                let area_n = v1.position.sub(v0).cross(v2.position.sub(v0));
                if area_n.is_finite() {
                    if let Some(a0) = accum.get_mut(face[0] as usize) {
                        *a0 = a0.add(area_n);
                    }
                    if let Some(a1) = accum.get_mut(i1) {
                        *a1 = a1.add(area_n);
                    }
                    if let Some(a2) = accum.get_mut(i2) {
                        *a2 = a2.add(area_n);
                    }
                }
            }
        }
        for (v, n) in self.vertices.iter_mut().zip(accum.into_iter()) {
            v.normal = n.normalized_or(v.normal.normalized_or(Vec3::Y));
        }
    }

    /// Apply a [`ModelingOp`] in-place.
    pub fn apply_op(&mut self, op: &ModelingOp) -> Result<(), String> {
        match op {
            ModelingOp::Extrude { face_indices, distance } => {
                self.op_extrude(face_indices, finite_or(*distance, 0.25));
                Ok(())
            }
            ModelingOp::Inset { face_indices, amount, depth } => {
                self.op_inset(face_indices, clamp01(*amount).clamp(0.02, 0.95), finite_or(*depth, 0.0));
                Ok(())
            }
            ModelingOp::Bevel { amount, segments } => {
                self.op_bevel(clamp01(*amount).clamp(0.01, 0.45), (*segments).clamp(1, 3));
                Ok(())
            }
            ModelingOp::LoopCut { axis, position } => {
                self.op_loop_cut((*axis) % 3, finite_or(*position, 0.0));
                Ok(())
            }
            ModelingOp::CatmullClarkSubdivide { iterations } => self.catmull_clark_subdivide(*iterations),
            ModelingOp::SmoothNormals => {
                self.recompute_smooth_normals();
                Ok(())
            }
            ModelingOp::Triangulate => {
                let tris = self.triangulated_indices();
                self.faces = tris.into_iter().map(|t| vec![t[0], t[1], t[2]]).collect();
                self.recompute_smooth_normals();
                Ok(())
            }
            ModelingOp::Transform { transform } => {
                self.apply_transform(transform);
                Ok(())
            }
        }
    }

    /// Bake a [`Transform3D`] directly into vertex positions and normals.
    pub fn apply_transform(&mut self, transform: &Transform3D) {
        let mat = transform.to_matrix();
        for v in &mut self.vertices {
            v.position = mat.transform_point(v.position).sanitize();
            v.normal = transform.transform_normal(v.normal);
        }
    }

    /// Extrude selected faces (or face 0 if `face_indices` is empty) along each face normal.
    fn op_extrude(&mut self, face_indices: &[usize], distance: f32) {
        if self.faces.is_empty() {
            return;
        }
        let targets: Vec<usize> = if face_indices.is_empty() {
            vec![0]
        } else {
            face_indices.iter().copied().filter(|&i| i < self.faces.len()).collect()
        };
        let mut new_faces = Vec::new();
        for fi in targets {
            let old_face = self.faces[fi].clone();
            if old_face.len() < 3 {
                continue;
            }
            let (_, normal) = self.face_centroid_and_normal(&old_face);
            let offset = normal.scale(distance);
            let mut top_ring = Vec::with_capacity(old_face.len());
            for &vi in &old_face {
                let Some(src) = self.vertices.get(vi as usize).copied() else { continue };
                let new_idx = self.vertices.len() as u32;
                self.vertices.push(Vertex::new(src.position.add(offset), normal, src.uv));
                top_ring.push(new_idx);
            }
            if top_ring.len() != old_face.len() {
                continue;
            }
            let n = old_face.len();
            for i in 0..n {
                let next = (i + 1) % n;
                new_faces.push(vec![old_face[i], old_face[next], top_ring[next], top_ring[i]]);
            }
            self.faces[fi] = top_ring;
        }
        self.faces.extend(new_faces);
        self.recompute_smooth_normals();
    }

    /// Inset selected faces (or all faces if `face_indices` is empty) toward each face centroid.
    fn op_inset(&mut self, face_indices: &[usize], amount: f32, depth: f32) {
        if self.faces.is_empty() {
            return;
        }
        let targets: Vec<usize> = if face_indices.is_empty() {
            (0..self.faces.len()).collect()
        } else {
            face_indices.iter().copied().filter(|&i| i < self.faces.len()).collect()
        };
        let mut side_faces = Vec::new();
        for fi in targets {
            let old_face = self.faces[fi].clone();
            if old_face.len() < 3 {
                continue;
            }
            let (center, normal) = self.face_centroid_and_normal(&old_face);
            let mut inner_ring = Vec::with_capacity(old_face.len());
            for &vi in &old_face {
                let Some(src) = self.vertices.get(vi as usize).copied() else { continue };
                let pos = src.position.lerp(center, amount).add(normal.scale(depth));
                let new_idx = self.vertices.len() as u32;
                self.vertices.push(Vertex::new(pos, src.normal, src.uv));
                inner_ring.push(new_idx);
            }
            if inner_ring.len() != old_face.len() {
                continue;
            }
            let n = old_face.len();
            for i in 0..n {
                let next = (i + 1) % n;
                side_faces.push(vec![old_face[i], old_face[next], inner_ring[next], inner_ring[i]]);
            }
            self.faces[fi] = inner_ring;
        }
        self.faces.extend(side_faces);
        self.recompute_smooth_normals();
    }

    /// Bevel all edges by shrinking each face slightly toward its centroid and stitching
    /// chamfer quads along every shared edge and corner polygon.
    fn op_bevel(&mut self, amount: f32, segments: u32) {
        for _ in 0..segments {
            self.bevel_single_pass(amount);
        }
        self.recompute_smooth_normals();
    }

    fn bevel_single_pass(&mut self, amount: f32) {
        if self.faces.is_empty() || self.vertices.is_empty() {
            return;
        }
        let old_verts = self.vertices.clone();
        let old_faces = self.faces.clone();

        let mut next_verts = Vec::new();
        let mut next_faces = Vec::new();
        // Map (face_idx, old_vert_idx) -> new inset vertex index
        let mut corner_map: HashMap<(usize, u32), u32> = HashMap::new();
        // Directed edge (a -> b) -> (face_idx, new_a, new_b)
        let mut directed_edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();

        for (fi, face) in old_faces.iter().enumerate() {
            if face.len() < 3 {
                continue;
            }
            let (center, _) = self.face_centroid_and_normal(face);
            let mut shrunk = Vec::with_capacity(face.len());
            for &vi in face {
                let Some(src) = old_verts.get(vi as usize).copied() else { continue };
                let pos = src.position.lerp(center, amount);
                let ni = next_verts.len() as u32;
                next_verts.push(Vertex::new(pos, src.normal, src.uv));
                corner_map.insert((fi, vi), ni);
                shrunk.push(ni);
            }
            if shrunk.len() != face.len() {
                continue;
            }
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                directed_edges.insert((a, b), (shrunk[i], shrunk[(i + 1) % face.len()]));
            }
            next_faces.push(shrunk);
        }

        // Stitch bevel quads across every interior shared edge.
        let mut visited_edges = BTreeSet::new();
        for (&(a, b), &(na, nb)) in &directed_edges {
            let key = edge_key(a, b);
            if !visited_edges.insert(key) {
                continue;
            }
            if let Some(&(nb_opp, na_opp)) = directed_edges.get(&(b, a)) {
                next_faces.push(vec![na, na_opp, nb_opp, nb]);
            }
        }

        // Stitch corner caps around each original vertex where >= 3 faces meet.
        let mut vert_corners: Vec<Vec<u32>> = vec![Vec::new(); old_verts.len()];
        for (&(_, old_v), &new_v) in &corner_map {
            if let Some(slot) = vert_corners.get_mut(old_v as usize) {
                slot.push(new_v);
            }
        }
        for (vi, mut ring) in vert_corners.into_iter().enumerate() {
            if ring.len() < 3 {
                continue;
            }
            let origin = old_verts[vi].position;
            let axis_n = old_verts[vi].normal.normalized_or(Vec3::Y);
            order_ring_around_normal(&next_verts, origin, axis_n, &mut ring);
            next_faces.push(ring);
        }

        self.vertices = next_verts;
        self.faces = next_faces;
    }

    /// Slice faces crossing `axis == position` (0=X, 1=Y, 2=Z) to insert a clean loop cut.
    fn op_loop_cut(&mut self, axis: u8, position: f32) {
        let axis_idx = (axis % 3) as usize;
        let mut split_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut out_faces = Vec::with_capacity(self.faces.len() + 16);

        for face in std::mem::take(&mut self.faces) {
            if face.len() < 3 {
                continue;
            }
            let mut neg_poly = Vec::new();
            let mut pos_poly = Vec::new();
            let mut crossed = false;

            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                let (Some(va), Some(vb)) = (self.vertices.get(a as usize).copied(), self.vertices.get(b as usize).copied()) else {
                    continue;
                };
                let da = va.position.axis(axis_idx) - position;
                let db = vb.position.axis(axis_idx) - position;
                if da <= 0.0 {
                    neg_poly.push(a);
                }
                if da >= 0.0 {
                    pos_poly.push(a);
                }
                if (da < -EPSILON && db > EPSILON) || (da > EPSILON && db < -EPSILON) {
                    crossed = true;
                    let key = edge_key(a, b);
                    let mid = if let Some(&existing) = split_cache.get(&key) {
                        existing
                    } else {
                        let t = (da / (da - db)).clamp(0.0, 1.0);
                        let v_new = Vertex::new(
                            va.position.lerp(vb.position, t),
                            va.normal.lerp(vb.normal, t).normalized_or(Vec3::Y),
                            va.uv.lerp(vb.uv, t),
                        );
                        let idx = self.vertices.len() as u32;
                        self.vertices.push(v_new);
                        split_cache.insert(key, idx);
                        idx
                    };
                    neg_poly.push(mid);
                    pos_poly.push(mid);
                }
            }

            if crossed && neg_poly.len() >= 3 && pos_poly.len() >= 3 {
                out_faces.push(neg_poly);
                out_faces.push(pos_poly);
            } else {
                out_faces.push(face);
            }
        }
        self.faces = out_faces;
        self.recompute_smooth_normals();
    }

    /// Catmull-Clark subdivision surface refinement (`iterations` times).
    pub fn catmull_clark_subdivide(&mut self, iterations: u32) -> Result<(), String> {
        let clamped = iterations.min(5);
        for _ in 0..clamped {
            self.catmull_clark_once()?;
        }
        Ok(())
    }

    fn catmull_clark_once(&mut self) -> Result<(), String> {
        if self.faces.is_empty() || self.vertices.is_empty() {
            return Ok(());
        }
        let adj = self.build_adjacency();
        let est_verts = self.vertices.len() + self.faces.len() + adj.edge_faces.len();
        if est_verts > MAX_SUBDIVIDE_VERTICES {
            return Err(format!(
                "Catmull-Clark subdivision would produce {est_verts} vertices (limit {MAX_SUBDIVIDE_VERTICES})"
            ));
        }

        let face_points = compute_face_points(self);
        let (edge_points, edge_index_map) = compute_edge_points(self, &adj, &face_points);
        let updated_orig = compute_updated_vertices(self, &adj, &face_points);

        let orig_count = updated_orig.len() as u32;
        let face_base = orig_count;
        let edge_base = face_base + face_points.len() as u32;

        let mut next_verts = Vec::with_capacity(est_verts);
        next_verts.extend(updated_orig);
        next_verts.extend(face_points);
        next_verts.extend(edge_points);

        let mut next_faces = Vec::with_capacity(self.faces.len() * 4);
        for (fi, face) in self.faces.iter().enumerate() {
            let n = face.len();
            if n < 3 {
                continue;
            }
            let fp_idx = face_base + fi as u32;
            for i in 0..n {
                let v_curr = face[i];
                let v_next = face[(i + 1) % n];
                let v_prev = face[(i + n - 1) % n];
                let (Some(&e_next), Some(&e_prev)) = (
                    edge_index_map.get(&edge_key(v_curr, v_next)),
                    edge_index_map.get(&edge_key(v_prev, v_curr)),
                ) else {
                    continue;
                };
                next_faces.push(vec![v_curr, edge_base + e_next, fp_idx, edge_base + e_prev]);
            }
        }

        self.vertices = next_verts;
        self.faces = next_faces;
        self.recompute_smooth_normals();
        Ok(())
    }
}

fn compute_face_points(mesh: &PolyMesh) -> Vec<Vertex> {
    let mut fps = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        let mut pos = Vec3::ZERO;
        let mut uv = Vec2::ZERO;
        let mut count = 0u32;
        for &vi in face {
            if let Some(v) = mesh.vertices.get(vi as usize) {
                pos = pos.add(v.position);
                uv = uv.add(v.uv);
                count += 1;
            }
        }
        if count > 0 {
            let inv = 1.0 / count as f32;
            fps.push(Vertex::new(pos.scale(inv), Vec3::Y, uv.scale(inv)));
        } else {
            fps.push(Vertex::default());
        }
    }
    fps
}

fn compute_edge_points(
    mesh: &PolyMesh,
    adj: &MeshAdjacency,
    face_points: &[Vertex],
) -> (Vec<Vertex>, HashMap<(u32, u32), u32>) {
    let mut keys: Vec<(u32, u32)> = adj.edge_faces.keys().copied().collect();
    keys.sort_unstable();

    let mut eps = Vec::with_capacity(keys.len());
    let mut map = HashMap::with_capacity(keys.len());
    for key in keys {
        let Some(faces) = adj.edge_faces.get(&key) else { continue };
        let (Some(va), Some(vb)) = (mesh.vertices.get(key.0 as usize), mesh.vertices.get(key.1 as usize)) else {
            continue;
        };
        let (pos, uv) = if faces.len() == 2 {
            let f0 = face_points[faces[0]];
            let f1 = face_points[faces[1]];
            let p = va.position.add(vb.position).add(f0.position).add(f1.position).scale(0.25);
            let u = va.uv.add(vb.uv).add(f0.uv).add(f1.uv).scale(0.25);
            (p, u)
        } else {
            (va.position.add(vb.position).scale(0.5), va.uv.add(vb.uv).scale(0.5))
        };
        let idx = eps.len() as u32;
        eps.push(Vertex::new(pos, Vec3::Y, uv));
        map.insert(key, idx);
    }
    (eps, map)
}

fn compute_updated_vertices(mesh: &PolyMesh, adj: &MeshAdjacency, face_points: &[Vertex]) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(mesh.vertices.len());
    for (vi, orig) in mesh.vertices.iter().enumerate() {
        let v_u32 = vi as u32;
        let neighbors = &adj.vertex_neighbors[vi];
        let inc_faces = &adj.vertex_faces[vi];

        let mut boundary_neighbors = Vec::new();
        for &nb in neighbors {
            if let Some(ef) = adj.edge_faces.get(&edge_key(v_u32, nb))
                && ef.len() < 2
            {
                boundary_neighbors.push(nb);
            }
        }

        if !boundary_neighbors.is_empty() {
            let mut sum_p = Vec3::ZERO;
            let mut sum_uv = Vec2::ZERO;
            let mut cnt = 0u32;
            for nb in boundary_neighbors {
                if let Some(vn) = mesh.vertices.get(nb as usize) {
                    sum_p = sum_p.add(vn.position);
                    sum_uv = sum_uv.add(vn.uv);
                    cnt += 1;
                }
            }
            if cnt == 2 {
                let p = orig.position.scale(0.75).add(sum_p.scale(0.125));
                let u = orig.uv.scale(0.75).add(sum_uv.scale(0.125));
                out.push(Vertex::new(p, orig.normal, u));
            } else {
                out.push(*orig);
            }
            continue;
        }

        let n = inc_faces.len();
        if n == 0 || neighbors.is_empty() {
            out.push(*orig);
            continue;
        }

        let mut f_pos = Vec3::ZERO;
        let mut f_uv = Vec2::ZERO;
        for &fi in inc_faces {
            if let Some(fp) = face_points.get(fi) {
                f_pos = f_pos.add(fp.position);
                f_uv = f_uv.add(fp.uv);
            }
        }
        let inv_f = 1.0 / n as f32;
        f_pos = f_pos.scale(inv_f);
        f_uv = f_uv.scale(inv_f);

        let mut r_pos = Vec3::ZERO;
        let mut r_uv = Vec2::ZERO;
        for &nb in neighbors {
            if let Some(vn) = mesh.vertices.get(nb as usize) {
                r_pos = r_pos.add(orig.position.add(vn.position).scale(0.5));
                r_uv = r_uv.add(orig.uv.add(vn.uv).scale(0.5));
            }
        }
        let inv_e = 1.0 / neighbors.len() as f32;
        r_pos = r_pos.scale(inv_e);
        r_uv = r_uv.scale(inv_e);

        let nf = n as f32;
        let (p, u) = if n >= 3 {
            let p = f_pos.add(r_pos.scale(2.0)).add(orig.position.scale(nf - 3.0)).scale(1.0 / nf);
            let u = f_uv.add(r_uv.scale(2.0)).add(orig.uv.scale(nf - 3.0)).scale(1.0 / nf);
            (p, u)
        } else {
            let p = f_pos.add(r_pos).add(orig.position).scale(1.0 / 3.0);
            let u = f_uv.add(r_uv).add(orig.uv).scale(1.0 / 3.0);
            (p, u)
        };
        out.push(Vertex::new(p, orig.normal, u));
    }
    out
}

fn order_ring_around_normal(verts: &[Vertex], origin: Vec3, normal: Vec3, ring: &mut [u32]) {
    let ref_axis = if normal.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let tangent = ref_axis.cross(normal).normalized_or(Vec3::X);
    let bitangent = normal.cross(tangent).normalized_or(Vec3::Z);
    ring.sort_by(|&a, &b| {
        let pa = verts.get(a as usize).map_or(Vec3::ZERO, |v| v.position.sub(origin));
        let pb = verts.get(b as usize).map_or(Vec3::ZERO, |v| v.position.sub(origin));
        let ang_a = pa.dot(bitangent).atan2(pa.dot(tangent));
        let ang_b = pb.dot(bitangent).atan2(pb.dot(tangent));
        ang_a.total_cmp(&ang_b)
    });
}

// ============================================================================
// Primitive Builders
// ============================================================================

/// Closed 8-vertex, 6-quad manifold box suitable for Catmull-Clark Sub-D.
pub fn build_box(size: [f32; 3]) -> PolyMesh {
    let hx = finite_or(size[0], 1.6).abs().max(0.05) * 0.5;
    let hy = finite_or(size[1], 1.6).abs().max(0.05) * 0.5;
    let hz = finite_or(size[2], 1.6).abs().max(0.05) * 0.5;

    let coords = [
        ([-hx, -hy, -hz], [0.0, 0.0]),
        ([hx, -hy, -hz], [1.0, 0.0]),
        ([hx, hy, -hz], [1.0, 1.0]),
        ([-hx, hy, -hz], [0.0, 1.0]),
        ([-hx, -hy, hz], [0.0, 0.0]),
        ([hx, -hy, hz], [1.0, 0.0]),
        ([hx, hy, hz], [1.0, 1.0]),
        ([-hx, hy, hz], [0.0, 1.0]),
    ];
    let vertices = coords
        .into_iter()
        .map(|(p, uv)| {
            let pos = Vec3::from_array(p);
            Vertex::new(pos, pos.normalized_or(Vec3::Y), Vec2::from_array(uv))
        })
        .collect();

    // Counter-clockwise outward winding for all 6 faces.
    let faces = vec![
        vec![4, 5, 6, 7], // +Z front
        vec![1, 0, 3, 2], // -Z back
        vec![5, 1, 2, 6], // +X right
        vec![0, 4, 7, 3], // -X left
        vec![7, 6, 2, 3], // +Y top
        vec![0, 1, 5, 4], // -Y bottom
    ];

    let mut mesh = PolyMesh { vertices, faces };
    mesh.recompute_smooth_normals();
    mesh
}

/// Subdivided icosahedron sphere with uniform triangle distribution (ideal for sculpting).
pub fn build_icosphere(radius: f32, subdivisions: u32) -> PolyMesh {
    let r = finite_or(radius, 1.0).abs().max(0.05);
    let sub = subdivisions.min(5);
    let t = (1.0 + 5.0_f32.sqrt()) * 0.5;

    let raw_pts = [
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];

    let mut positions: Vec<Vec3> = raw_pts.into_iter().map(|p| p.normalized().scale(r)).collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    for _ in 0..sub {
        let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = ico_midpoint(a, b, r, &mut positions, &mut mid_cache);
            let bc = ico_midpoint(b, c, r, &mut positions, &mut mid_cache);
            let ca = ico_midpoint(c, a, r, &mut positions, &mut mid_cache);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let vertices = positions
        .into_iter()
        .map(|p| {
            let n = p.normalized_or(Vec3::Y);
            let u = 0.5 + n.z.atan2(n.x) / TAU;
            let v = 0.5 - n.y.clamp(-1.0, 1.0).asin() / PI;
            Vertex::new(p, n, Vec2::new(u, v))
        })
        .collect();
    let faces = tris.into_iter().map(|[a, b, c]| vec![a, b, c]).collect();
    PolyMesh { vertices, faces }
}

fn ico_midpoint(
    a: u32,
    b: u32,
    radius: f32,
    positions: &mut Vec<Vec3>,
    cache: &mut HashMap<(u32, u32), u32>,
) -> u32 {
    let key = edge_key(a, b);
    if let Some(&idx) = cache.get(&key) {
        return idx;
    }
    let mid = positions[a as usize].add(positions[b as usize]).scale(0.5).normalized_or(Vec3::Y).scale(radius);
    let idx = positions.len() as u32;
    positions.push(mid);
    cache.insert(key, idx);
    idx
}

/// Latitude-longitude UV sphere.
pub fn build_uv_sphere(radius: f32, segments: u32, rings: u32) -> PolyMesh {
    let r = finite_or(radius, 1.0).abs().max(0.05);
    let segs = segments.clamp(6, 96);
    let rgs = rings.clamp(4, 64);

    let mut vertices = Vec::new();
    let mut faces = Vec::new();

    // Top pole (0)
    vertices.push(Vertex::new(Vec3::new(0.0, r, 0.0), Vec3::Y, Vec2::new(0.5, 0.0)));

    for ring in 1..rgs {
        let phi = PI * (ring as f32 / rgs as f32);
        let (sin_p, cos_p) = phi.sin_cos();
        for seg in 0..segs {
            let theta = TAU * (seg as f32 / segs as f32);
            let (sin_t, cos_t) = theta.sin_cos();
            let n = Vec3::new(sin_p * cos_t, cos_p, sin_p * sin_t);
            let uv = Vec2::new(seg as f32 / segs as f32, ring as f32 / rgs as f32);
            vertices.push(Vertex::new(n.scale(r), n, uv));
        }
    }

    // Bottom pole
    let bottom_idx = vertices.len() as u32;
    vertices.push(Vertex::new(Vec3::new(0.0, -r, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec2::new(0.5, 1.0)));

    // Top cap
    for seg in 0..segs {
        let next = (seg + 1) % segs;
        faces.push(vec![0, 1 + next, 1 + seg]);
    }
    // Middle quad bands
    for ring in 0..(rgs - 2) {
        let row0 = 1 + ring * segs;
        let row1 = row0 + segs;
        for seg in 0..segs {
            let next = (seg + 1) % segs;
            faces.push(vec![row0 + seg, row0 + next, row1 + next, row1 + seg]);
        }
    }
    // Bottom cap
    let last_row = 1 + (rgs - 2) * segs;
    for seg in 0..segs {
        let next = (seg + 1) % segs;
        faces.push(vec![bottom_idx, last_row + seg, last_row + next]);
    }

    PolyMesh { vertices, faces }
}

/// Closed cylinder with top and bottom caps.
pub fn build_cylinder(radius: f32, height: f32, segments: u32) -> PolyMesh {
    let r = finite_or(radius, 1.0).abs().max(0.05);
    let hh = finite_or(height, 2.0).abs().max(0.05) * 0.5;
    let segs = segments.clamp(6, 96);

    let mut vertices = Vec::with_capacity((segs * 2 + 2) as usize);
    let mut faces = Vec::with_capacity((segs * 3) as usize);

    for seg in 0..segs {
        let theta = TAU * (seg as f32 / segs as f32);
        let (s, c) = theta.sin_cos();
        let n = Vec3::new(c, 0.0, s);
        let u = seg as f32 / segs as f32;
        vertices.push(Vertex::new(Vec3::new(r * c, hh, r * s), n, Vec2::new(u, 0.0)));
        vertices.push(Vertex::new(Vec3::new(r * c, -hh, r * s), n, Vec2::new(u, 1.0)));
    }
    let top_center = vertices.len() as u32;
    vertices.push(Vertex::new(Vec3::new(0.0, hh, 0.0), Vec3::Y, Vec2::new(0.5, 0.5)));
    let bot_center = vertices.len() as u32;
    vertices.push(Vertex::new(Vec3::new(0.0, -hh, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec2::new(0.5, 0.5)));

    for seg in 0..segs {
        let next = (seg + 1) % segs;
        let t0 = seg * 2;
        let b0 = t0 + 1;
        let t1 = next * 2;
        let b1 = t1 + 1;
        faces.push(vec![t0, t1, b1, b0]);
        faces.push(vec![top_center, t1, t0]);
        faces.push(vec![bot_center, b0, b1]);
    }

    let mut mesh = PolyMesh { vertices, faces };
    mesh.recompute_smooth_normals();
    mesh
}

/// Closed quad torus.
pub fn build_torus(major_r: f32, minor_r: f32, major_segs: u32, minor_segs: u32) -> PolyMesh {
    let maj = finite_or(major_r, 1.1).abs().max(0.1);
    let min = finite_or(minor_r, 0.36).abs().max(0.03).min(maj * 0.9);
    let majs = major_segs.clamp(8, 96);
    let mins = minor_segs.clamp(6, 64);

    let mut vertices = Vec::with_capacity((majs * mins) as usize);
    let mut faces = Vec::with_capacity((majs * mins) as usize);

    for i in 0..majs {
        let u = i as f32 / majs as f32;
        let theta = TAU * u;
        let (st, ct) = theta.sin_cos();
        for j in 0..mins {
            let v = j as f32 / mins as f32;
            let phi = TAU * v;
            let (sp, cp) = phi.sin_cos();
            let ring_r = maj + min * cp;
            let pos = Vec3::new(ring_r * ct, min * sp, ring_r * st);
            let n = Vec3::new(cp * ct, sp, cp * st).normalized_or(Vec3::Y);
            vertices.push(Vertex::new(pos, n, Vec2::new(u, v)));
        }
    }

    for i in 0..majs {
        let ni = (i + 1) % majs;
        for j in 0..mins {
            let nj = (j + 1) % mins;
            let a = i * mins + j;
            let b = ni * mins + j;
            let c = ni * mins + nj;
            let d = i * mins + nj;
            faces.push(vec![a, b, c, d]);
        }
    }

    PolyMesh { vertices, faces }
}

/// Subdivided ground plane on the XZ plane (`y = 0`).
pub fn build_plane(width: f32, depth: f32, subdivisions: u32) -> PolyMesh {
    let w = finite_or(width, 2.0).abs().max(0.05);
    let d = finite_or(depth, 2.0).abs().max(0.05);
    let n = subdivisions.clamp(1, 64);
    let stride = n + 1;

    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    let mut faces = Vec::with_capacity((n * n) as usize);

    for z in 0..=n {
        let fz = z as f32 / n as f32;
        for x in 0..=n {
            let fx = x as f32 / n as f32;
            let pos = Vec3::new((fx - 0.5) * w, 0.0, (fz - 0.5) * d);
            vertices.push(Vertex::new(pos, Vec3::Y, Vec2::new(fx, fz)));
        }
    }

    for z in 0..n {
        for x in 0..n {
            let a = z * stride + x;
            let b = a + 1;
            let c = (z + 1) * stride + x + 1;
            let d_idx = (z + 1) * stride + x;
            faces.push(vec![a, d_idx, c, b]);
        }
    }

    PolyMesh { vertices, faces }
}

/// Closed cone with circular base.
pub fn build_cone(radius: f32, height: f32, segments: u32) -> PolyMesh {
    let r = finite_or(radius, 1.0).abs().max(0.05);
    let hh = finite_or(height, 2.0).abs().max(0.05) * 0.5;
    let segs = segments.clamp(6, 96);

    let mut vertices = Vec::with_capacity((segs + 2) as usize);
    let mut faces = Vec::with_capacity((segs * 2) as usize);

    vertices.push(Vertex::new(Vec3::new(0.0, hh, 0.0), Vec3::Y, Vec2::new(0.5, 0.0)));
    for seg in 0..segs {
        let theta = TAU * (seg as f32 / segs as f32);
        let (s, c) = theta.sin_cos();
        let n = Vec3::new(c, r / (2.0 * hh), s).normalized_or(Vec3::Y);
        vertices.push(Vertex::new(Vec3::new(r * c, -hh, r * s), n, Vec2::new(seg as f32 / segs as f32, 1.0)));
    }
    let bot_center = vertices.len() as u32;
    vertices.push(Vertex::new(Vec3::new(0.0, -hh, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec2::new(0.5, 0.5)));

    for seg in 0..segs {
        let next = (seg + 1) % segs;
        let v0 = 1 + seg;
        let v1 = 1 + next;
        faces.push(vec![0, v1, v0]);
        faces.push(vec![bot_center, v0, v1]);
    }

    let mut mesh = PolyMesh { vertices, faces };
    mesh.recompute_smooth_normals();
    mesh
}

/// Pure-Rust geometric 3D extruded text builder (uses 5x7 crisp block-extrusion glyphs,
/// zero external font files needed, clean watertight solid quads).
pub fn build_extruded_text(text: &str, depth: f32, size: f32) -> PolyMesh {
    let clean: String = text.chars().take(24).map(|c| c.to_ascii_uppercase()).collect();
    let chars: Vec<char> = if clean.trim().is_empty() { vec!['3', 'D'] } else { clean.chars().collect() };
    let d = finite_or(depth, 0.35).abs().max(0.05);
    let s = finite_or(size, 1.0).abs().max(0.1);
    let cell = s * 0.14;
    let char_advance = cell * 6.2;
    let total_w = chars.len() as f32 * char_advance - cell * 1.2;
    let start_x = -total_w * 0.5;
    let start_y = -cell * 3.5;

    let mut mesh = PolyMesh::default();
    for (ci, ch) in chars.into_iter().enumerate() {
        let rows = glyph_bitmap_5x7(ch);
        let ox = start_x + ci as f32 * char_advance;
        for (ry, &mask) in rows.iter().enumerate() {
            let y = start_y + (6 - ry) as f32 * cell;
            for rx in 0..5 {
                if (mask & (1 << (4 - rx))) != 0 {
                    let x = ox + rx as f32 * cell;
                    append_voxel_box(&mut mesh, Vec3::new(x, y, -d * 0.5), Vec3::new(cell, cell, d));
                }
            }
        }
    }
    mesh.recompute_smooth_normals();
    mesh
}

fn append_voxel_box(mesh: &mut PolyMesh, min: Vec3, dim: Vec3) {
    let base = mesh.vertices.len() as u32;
    let max = min.add(dim);
    let pts = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    for p in pts {
        mesh.vertices.push(Vertex::new(p, Vec3::Y, Vec2::ZERO));
    }
    let local_faces = [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [5, 1, 2, 6],
        [0, 4, 7, 3],
        [7, 6, 2, 3],
        [0, 1, 5, 4],
    ];
    for f in local_faces {
        mesh.faces.push(vec![base + f[0], base + f[1], base + f[2], base + f[3]]);
    }
}

fn glyph_bitmap_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}
