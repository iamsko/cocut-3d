//! Unified CoCut Studio 3D scene graph document, default studio starter setup,
//! and multi-pass render / cross-studio bridge helpers.

use serde::{Deserialize, Serialize};

use crate::animation::{
    AnimationTimeline, BridgePassSlices, CameraRig, CrossStudioBridgePacket, CrossStudioTarget,
};
use crate::math::{Transform3D, Vec3};
use crate::mesh::{MeshAdjacency, PolyMesh, PrimitiveKind};
use crate::renderer::{LightingRig, PbrMaterial, RenderItem, RenderPasses, RenderQuality, render_scene_passes};
use crate::sculpt::{SculptBvh, SculptDeltaSnapshot, SculptHistory, SculptSettings, SculptStrokeDab, apply_sculpt_dab};

/// Single 3D object node in the Studio 3D Outliner hierarchy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneObject {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub transform: Transform3D,
    pub mesh: PolyMesh,
    pub material: PbrMaterial,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primitive_kind: Option<PrimitiveKind>,
}

/// Complete serializable Studio 3D scene document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Studio3DScene {
    pub name: String,
    pub objects: Vec<SceneObject>,
    pub selected_id: Option<u64>,
    pub camera: CameraRig,
    pub lighting: LightingRig,
    pub animation: AnimationTimeline,
    pub sculpt: SculptSettings,
    pub low_spec: bool,
    pub next_id: u64,
}

impl Default for Studio3DScene {
    fn default() -> Self {
        Self::default_studio_scene()
    }
}

impl Studio3DScene {
    /// Create a clean starter scene with a smooth studio clay sphere on a subtle matte plinth
    /// lit by a dramatic 3-point Key/Fill/Rim rig.
    pub fn default_studio_scene() -> Self {
        let mut scene = Self {
            name: "Untitled 3D Scene".to_string(),
            objects: Vec::new(),
            selected_id: None,
            camera: CameraRig::default(),
            lighting: LightingRig::dramatic_three_point(),
            animation: AnimationTimeline::default(),
            sculpt: SculptSettings::default(),
            low_spec: false,
            next_id: 1,
        };

        let hero_id = scene.add_primitive(
            "Hero Clay Sphere",
            PrimitiveKind::Icosphere { radius: 1.05, subdivisions: 3 },
            Transform3D {
                translation: Vec3::new(0.0, 0.25, 0.0),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::ONE,
            },
            PbrMaterial::studio_clay(),
        );
        scene.add_primitive(
            "Studio Plinth",
            PrimitiveKind::Cylinder { radius: 1.65, height: 0.24, segments: 32 },
            Transform3D {
                translation: Vec3::new(0.0, -0.96, 0.0),
                rotation_deg: Vec3::ZERO,
                scale: Vec3::ONE,
            },
            PbrMaterial::matte_obsidian(),
        );
        scene.selected_id = Some(hero_id);
        scene
    }

    /// Add a new procedural primitive object and return its unique ID.
    pub fn add_primitive(
        &mut self,
        name: impl Into<String>,
        kind: PrimitiveKind,
        transform: Transform3D,
        material: PbrMaterial,
    ) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mesh = PolyMesh::from_primitive(&kind);
        self.objects.push(SceneObject {
            id,
            name: name.into(),
            visible: true,
            locked: false,
            transform,
            mesh,
            material,
            primitive_kind: Some(kind),
        });
        self.selected_id = Some(id);
        id
    }

    /// Add a custom mesh (e.g., imported from OBJ or GLB).
    pub fn add_custom_mesh(
        &mut self,
        name: impl Into<String>,
        mesh: PolyMesh,
        material: PbrMaterial,
    ) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.objects.push(SceneObject {
            id,
            name: name.into(),
            visible: true,
            locked: false,
            transform: Transform3D::IDENTITY,
            mesh,
            material,
            primitive_kind: None,
        });
        self.selected_id = Some(id);
        id
    }

    pub fn get_object(&self, id: u64) -> Option<&SceneObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn get_object_mut(&mut self, id: u64) -> Option<&mut SceneObject> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    /// Resolve an explicit object ID or fall back to the currently selected object (or first object).
    pub fn resolve_target_id(&self, explicit: Option<u64>) -> Option<u64> {
        if let Some(id) = explicit {
            return self.get_object(id).map(|o| o.id);
        }
        if let Some(sel) = self.selected_id
            && self.get_object(sel).is_some()
        {
            return Some(sel);
        }
        self.objects.first().map(|o| o.id)
    }

    /// Total vertices across visible objects.
    pub fn total_vertices(&self) -> usize {
        self.objects.iter().filter(|o| o.visible).map(|o| o.mesh.vertices.len()).sum()
    }

    /// Total triangles across visible objects.
    pub fn total_triangles(&self) -> usize {
        self.objects.iter().filter(|o| o.visible).map(|o| o.mesh.triangle_count()).sum()
    }

    /// Apply a BVH-accelerated sculpt dab to the target object and push an undo snapshot.
    pub fn sculpt_object_with_cache(
        &mut self,
        object_id: u64,
        dab: &SculptStrokeDab,
        bvh: &mut SculptBvh,
        adjacency: &MeshAdjacency,
        history: &mut SculptHistory,
    ) -> Option<SculptDeltaSnapshot> {
        let settings = self.sculpt.clone();
        let obj = self.get_object_mut(object_id)?;
        if obj.locked {
            return None;
        }
        let snap = apply_sculpt_dab(object_id, &mut obj.mesh, bvh, adjacency, &settings, dab);
        if !snap.entries.is_empty() {
            history.push(snap.clone());
        }
        Some(snap)
    }

    /// Render the scene at its current time (applying animated camera/object tracks when active).
    pub fn render_passes(&self, width: u32, height: u32, quality: RenderQuality) -> RenderPasses {
        let t = self.animation.current_time_sec;
        let cam = self.animation.sample_camera(t, &self.camera).unwrap_or_else(|| self.camera.clone());
        let items: Vec<RenderItem<'_>> = self
            .objects
            .iter()
            .filter(|o| o.visible)
            .map(|o| {
                let transform = self.animation.sample_object_transform(o.id, t).unwrap_or(o.transform);
                RenderItem { mesh: &o.mesh, transform, material: &o.material }
            })
            .collect();
        let mut q = quality;
        if self.low_spec {
            q.low_spec = true;
        }
        render_scene_passes(&items, &cam, &self.lighting, width, height, q)
    }

    /// Render all passes and package them into a Cross-Studio Live Bridge handoff packet.
    pub fn build_bridge_packet(
        &self,
        target: CrossStudioTarget,
        width: u32,
        height: u32,
        quality: RenderQuality,
    ) -> CrossStudioBridgePacket {
        let passes = self.render_passes(width, height, quality);
        let depth_rgba = passes.depth_preview_rgba(self.camera.near, self.camera.far);
        let normal_rgba = passes.normal_preview_rgba();
        let slices = BridgePassSlices {
            width: passes.width,
            height: passes.height,
            beauty_rgba: &passes.beauty_rgba,
            depth_rgba: &depth_rgba,
            normal_rgba: &normal_rgba,
        };
        CrossStudioBridgePacket::from_buffers(target, &self.name, &self.camera, &slices)
    }
}
