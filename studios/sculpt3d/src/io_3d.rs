//! Pure-Rust Wavefront OBJ and Khronos glTF 2.0 / GLB binary importer and exporter.
//!
//! Zero external geometry I/O dependencies, strict bounds checking on binary slices,
//! and zero panics on malformed or truncated files.

use std::collections::HashMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::math::{Vec2, Vec3, clamp01, finite_or};
use crate::mesh::{PolyMesh, Vertex};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

/// Compact PBR material summary carried through glTF/GLB export and import.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlbMaterialInfo {
    pub name: String,
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
}

impl Default for GlbMaterialInfo {
    fn default() -> Self {
        Self {
            name: "StudioClay".to_string(),
            albedo: [0.76, 0.72, 0.68],
            metallic: 0.05,
            roughness: 0.48,
            emissive: [0.0, 0.0, 0.0],
        }
    }
}

/// Export a [`PolyMesh`] to Wavefront OBJ text without per-line temporary `String` allocations.
pub fn export_obj(mesh: &PolyMesh, object_name: &str) -> String {
    let est = 128 + mesh.vertices.len() * 64 + mesh.faces.len() * 32;
    let mut out = String::with_capacity(est);
    let safe_name: String = object_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let label = if safe_name.is_empty() { "Mesh" } else { safe_name.as_str() };

    let _ = writeln!(out, "# CoCut Studio 3D OBJ Export");
    let _ = writeln!(out, "o {label}");

    for v in &mesh.vertices {
        let p = v.position.sanitize();
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", p.x, p.y, p.z);
    }
    for v in &mesh.vertices {
        let u = finite_or(v.uv.x, 0.0);
        let vv = finite_or(v.uv.y, 0.0);
        let _ = writeln!(out, "vt {:.6} {:.6}", u, vv);
    }
    for v in &mesh.vertices {
        let n = v.normal.normalized_or(Vec3::Y);
        let _ = writeln!(out, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
    }
    for face in &mesh.faces {
        if face.len() < 3 {
            continue;
        }
        let _ = write!(out, "f");
        for &idx in face {
            let one = idx.saturating_add(1);
            let _ = write!(out, " {one}/{one}/{one}");
        }
        let _ = writeln!(out);
    }
    out
}

/// Parse Wavefront OBJ text into an indexed [`PolyMesh`].
pub fn import_obj(src: &str) -> Result<PolyMesh, String> {
    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut dedup: HashMap<(usize, Option<usize>, Option<usize>), u32> = HashMap::new();
    let mut any_normals = false;

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        match tag {
            "v" => {
                if let Some(p) = parse_vec3(&mut parts) {
                    positions.push(p);
                }
            }
            "vt" => {
                if let Some(uv) = parse_vec2(&mut parts) {
                    uvs.push(uv);
                }
            }
            "vn" => {
                if let Some(n) = parse_vec3(&mut parts) {
                    normals.push(n.normalized_or(Vec3::Y));
                    any_normals = true;
                }
            }
            "f" => {
                let mut face = Vec::new();
                for token in parts {
                    let Some((pi, ti, ni)) = parse_obj_face_vertex(token, positions.len(), uvs.len(), normals.len()) else {
                        continue;
                    };
                    let key = (pi, ti, ni);
                    let idx = if let Some(&existing) = dedup.get(&key) {
                        existing
                    } else {
                        let pos = positions[pi];
                        let uv = ti.and_then(|i| uvs.get(i).copied()).unwrap_or(Vec2::ZERO);
                        let norm = ni.and_then(|i| normals.get(i).copied()).unwrap_or(Vec3::Y);
                        let id = vertices.len() as u32;
                        vertices.push(Vertex::new(pos, norm, uv));
                        dedup.insert(key, id);
                        id
                    };
                    face.push(idx);
                }
                if face.len() >= 3 {
                    faces.push(face);
                }
            }
            _ => {}
        }
    }

    if vertices.is_empty() || faces.is_empty() {
        return Err("OBJ input contained no valid geometry faces".to_string());
    }
    let mut mesh = PolyMesh { vertices, faces };
    if !any_normals {
        mesh.recompute_smooth_normals();
    }
    Ok(mesh)
}

fn parse_vec3<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Option<Vec3> {
    let x = parts.next()?.parse::<f32>().ok()?;
    let y = parts.next()?.parse::<f32>().ok()?;
    let z = parts.next()?.parse::<f32>().ok()?;
    Some(Vec3::new(x, y, z).sanitize())
}

fn parse_vec2<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Option<Vec2> {
    let u = parts.next()?.parse::<f32>().ok()?;
    let v = parts.next()?.parse::<f32>().ok()?;
    Some(Vec2::new(finite_or(u, 0.0), finite_or(v, 0.0)))
}

fn resolve_obj_index(raw: &str, len: usize) -> Option<usize> {
    let parsed = raw.parse::<isize>().ok()?;
    if parsed == 0 || len == 0 {
        return None;
    }
    let idx = if parsed > 0 {
        (parsed - 1) as usize
    } else {
        let back = (-parsed) as usize;
        len.checked_sub(back)?
    };
    (idx < len).then_some(idx)
}

fn parse_obj_face_vertex(
    token: &str,
    pos_len: usize,
    uv_len: usize,
    norm_len: usize,
) -> Option<(usize, Option<usize>, Option<usize>)> {
    let mut segs = token.split('/');
    let p_raw = segs.next()?;
    let pi = resolve_obj_index(p_raw, pos_len)?;
    let ti = segs.next().and_then(|s| if s.is_empty() { None } else { resolve_obj_index(s, uv_len) });
    let ni = segs.next().and_then(|s| if s.is_empty() { None } else { resolve_obj_index(s, norm_len) });
    Some((pi, ti, ni))
}

/// Export a [`PolyMesh`] and material into a Khronos glTF 2.0 binary (`.glb`) buffer.
pub fn export_glb(mesh: &PolyMesh, object_name: &str, mat: &GlbMaterialInfo) -> Result<Vec<u8>, String> {
    let tris = mesh.triangulated_indices();
    if mesh.vertices.is_empty() || tris.is_empty() {
        return Err("cannot export empty mesh to GLB".to_string());
    }

    let v_count = mesh.vertices.len();
    let idx_count = tris.len() * 3;
    let pos_bytes_len = v_count * 12;
    let norm_bytes_len = v_count * 12;
    let uv_bytes_len = v_count * 8;
    let idx_bytes_len = idx_count * 4;

    let norm_offset = pos_bytes_len;
    let uv_offset = norm_offset + norm_bytes_len;
    let idx_offset = uv_offset + uv_bytes_len;
    let raw_bin_len = idx_offset + idx_bytes_len;
    let padded_bin_len = align4(raw_bin_len);

    let mut bin = Vec::with_capacity(padded_bin_len);
    let mut min_p = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut max_p = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);

    for v in &mesh.vertices {
        let p = v.position.sanitize();
        min_p = min_p.min(p);
        max_p = max_p.max(p);
        bin.extend_from_slice(&p.x.to_le_bytes());
        bin.extend_from_slice(&p.y.to_le_bytes());
        bin.extend_from_slice(&p.z.to_le_bytes());
    }
    for v in &mesh.vertices {
        let n = v.normal.normalized_or(Vec3::Y);
        bin.extend_from_slice(&n.x.to_le_bytes());
        bin.extend_from_slice(&n.y.to_le_bytes());
        bin.extend_from_slice(&n.z.to_le_bytes());
    }
    for v in &mesh.vertices {
        bin.extend_from_slice(&finite_or(v.uv.x, 0.0).to_le_bytes());
        bin.extend_from_slice(&finite_or(v.uv.y, 0.0).to_le_bytes());
    }
    for tri in &tris {
        for &i in tri {
            bin.extend_from_slice(&i.to_le_bytes());
        }
    }
    while bin.len() < padded_bin_len {
        bin.push(0);
    }

    let gltf_json = build_gltf_json(
        object_name,
        mat,
        &GltfBufferLayout {
            v_count,
            idx_count,
            pos_bytes_len,
            norm_offset,
            norm_bytes_len,
            uv_offset,
            uv_bytes_len,
            idx_offset,
            idx_bytes_len,
            total_bin_len: bin.len(),
            min_p,
            max_p,
        },
    );
    let mut json_bytes = serde_json::to_vec(&gltf_json).map_err(|e| format!("glTF JSON serialize failed: {e}"))?;
    let padded_json_len = align4(json_bytes.len());
    while json_bytes.len() < padded_json_len {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let total_u32 = u32::try_from(total_len).map_err(|_| "GLB exceeds 4 GiB container limit".to_string())?;
    let mut out = Vec::with_capacity(total_len);

    // 12-byte GLB header
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&total_u32.to_le_bytes());

    // JSON chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    // BIN chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);

    Ok(out)
}

struct GltfBufferLayout {
    v_count: usize,
    idx_count: usize,
    pos_bytes_len: usize,
    norm_offset: usize,
    norm_bytes_len: usize,
    uv_offset: usize,
    uv_bytes_len: usize,
    idx_offset: usize,
    idx_bytes_len: usize,
    total_bin_len: usize,
    min_p: Vec3,
    max_p: Vec3,
}

fn build_gltf_json(object_name: &str, mat: &GlbMaterialInfo, layout: &GltfBufferLayout) -> Value {
    json!({
        "asset": {
            "version": "2.0",
            "generator": "CoCut Studio 3D"
        },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": object_name, "mesh": 0 }],
        "materials": [{
            "name": mat.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [
                    clamp01(mat.albedo[0]),
                    clamp01(mat.albedo[1]),
                    clamp01(mat.albedo[2]),
                    1.0
                ],
                "metallicFactor": clamp01(mat.metallic),
                "roughnessFactor": clamp01(mat.roughness)
            },
            "emissiveFactor": [
                clamp01(mat.emissive[0]),
                clamp01(mat.emissive[1]),
                clamp01(mat.emissive[2])
            ]
        }],
        "meshes": [{
            "name": object_name,
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3,
                "material": 0
            }]
        }],
        "buffers": [{
            "byteLength": layout.total_bin_len
        }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": layout.pos_bytes_len, "target": 34962 },
            { "buffer": 0, "byteOffset": layout.norm_offset, "byteLength": layout.norm_bytes_len, "target": 34962 },
            { "buffer": 0, "byteOffset": layout.uv_offset, "byteLength": layout.uv_bytes_len, "target": 34962 },
            { "buffer": 0, "byteOffset": layout.idx_offset, "byteLength": layout.idx_bytes_len, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": layout.v_count,
                "type": "VEC3",
                "min": [layout.min_p.x, layout.min_p.y, layout.min_p.z],
                "max": [layout.max_p.x, layout.max_p.y, layout.max_p.z]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": layout.v_count,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": layout.v_count,
                "type": "VEC2"
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": layout.idx_count,
                "type": "SCALAR"
            }
        ]
    })
}

/// Import a Khronos glTF 2.0 binary (`.glb`) container into a [`PolyMesh`] and [`GlbMaterialInfo`].
pub fn import_glb(bytes: &[u8]) -> Result<(PolyMesh, GlbMaterialInfo), String> {
    let declared_len = validate_glb_header(bytes)?;
    let (json_slice, bin_slice) = extract_glb_chunks(&bytes[..declared_len])?;
    let root: Value = serde_json::from_slice(json_slice).map_err(|e| format!("invalid glTF JSON chunk: {e}"))?;
    let primitive = first_glb_primitive(&root)?;
    let mesh = decode_glb_primitive(&root, primitive, bin_slice)?;
    let mat = parse_glb_material(&root, primitive);
    Ok((mesh, mat))
}

fn validate_glb_header(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < 20 {
        return Err("GLB buffer too short for header".to_string());
    }
    let magic = read_u32_le(bytes, 0)?;
    let version = read_u32_le(bytes, 4)?;
    let declared_len = read_u32_le(bytes, 8)? as usize;
    if magic != GLB_MAGIC {
        return Err("invalid GLB magic header".to_string());
    }
    if version != GLB_VERSION {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    if declared_len > bytes.len() || declared_len < 20 {
        return Err("GLB declared length exceeds buffer bounds".to_string());
    }
    Ok(declared_len)
}

fn first_glb_primitive(root: &Value) -> Result<&Value, String> {
    root.get("meshes")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|m| m.get("primitives"))
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| "GLB contains no mesh primitives".to_string())
}

fn decode_glb_primitive(root: &Value, primitive: &Value, bin_slice: &[u8]) -> Result<PolyMesh, String> {
    let attrs = primitive
        .get("attributes")
        .and_then(Value::as_object)
        .ok_or_else(|| "GLB primitive missing attributes".to_string())?;
    let pos_acc = attrs
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| "GLB primitive missing POSITION accessor".to_string())? as usize;

    let positions = read_vec3_accessor(root, bin_slice, pos_acc)?;
    let normals = attrs
        .get("NORMAL")
        .and_then(Value::as_u64)
        .and_then(|i| read_vec3_accessor(root, bin_slice, i as usize).ok());
    let uvs = attrs
        .get("TEXCOORD_0")
        .and_then(Value::as_u64)
        .and_then(|i| read_vec2_accessor(root, bin_slice, i as usize).ok());

    let vertices = assemble_glb_vertices(&positions, normals.as_deref(), uvs.as_deref());
    let indices: Vec<u32> = if let Some(idx_acc) = primitive.get("indices").and_then(Value::as_u64) {
        read_index_accessor(root, bin_slice, idx_acc as usize)?
    } else {
        (0..vertices.len() as u32).collect()
    };

    let faces = build_valid_tri_faces(&indices, vertices.len());
    if faces.is_empty() {
        return Err("GLB mesh contained no valid triangles".to_string());
    }
    let mut mesh = PolyMesh { vertices, faces };
    if normals.is_none() {
        mesh.recompute_smooth_normals();
    }
    Ok(mesh)
}

fn assemble_glb_vertices(positions: &[Vec3], normals: Option<&[Vec3]>, uvs: Option<&[Vec2]>) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(positions.len());
    for (i, &pos) in positions.iter().enumerate() {
        let n = normals
            .and_then(|ns| ns.get(i).copied())
            .unwrap_or(Vec3::Y)
            .normalized_or(Vec3::Y);
        let uv = uvs.and_then(|ts| ts.get(i).copied()).unwrap_or(Vec2::ZERO);
        vertices.push(Vertex::new(pos, n, uv));
    }
    vertices
}

fn build_valid_tri_faces(indices: &[u32], vert_len: usize) -> Vec<Vec<u32>> {
    let mut faces = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        if (tri[0] as usize) < vert_len && (tri[1] as usize) < vert_len && (tri[2] as usize) < vert_len {
            faces.push(vec![tri[0], tri[1], tri[2]]);
        }
    }
    faces
}

fn extract_glb_chunks(bytes: &[u8]) -> Result<(&[u8], &[u8]), String> {
    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let len = read_u32_le(bytes, offset)? as usize;
        let kind = read_u32_le(bytes, offset + 4)?;
        let start = offset + 8;
        let end = start.checked_add(len).ok_or_else(|| "GLB chunk length overflow".to_string())?;
        if end > bytes.len() {
            return Err("GLB chunk truncated".to_string());
        }
        match kind {
            CHUNK_JSON if json_chunk.is_none() => json_chunk = Some(&bytes[start..end]),
            CHUNK_BIN if bin_chunk.is_none() => bin_chunk = Some(&bytes[start..end]),
            _ => {}
        }
        offset = end;
    }

    let j = json_chunk.ok_or_else(|| "GLB missing JSON chunk".to_string())?;
    let b = bin_chunk.ok_or_else(|| "GLB missing BIN chunk".to_string())?;
    Ok((j, b))
}

fn accessor_slice<'a>(root: &Value, bin: &'a [u8], acc_idx: usize) -> Result<(&'a [u8], usize, usize, u64), String> {
    let acc = root
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!("missing glTF accessor {acc_idx}"))?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("accessor {acc_idx} missing bufferView"))? as usize;
    let count = acc
        .get("count")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("accessor {acc_idx} missing count"))? as usize;
    let comp_type = acc.get("componentType").and_then(Value::as_u64).unwrap_or(0);
    let acc_offset = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;

    let bv = root
        .get("bufferViews")
        .and_then(Value::as_array)
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!("missing glTF bufferView {bv_idx}"))?;
    let bv_offset = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bv_len = bv
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("bufferView {bv_idx} missing byteLength"))? as usize;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;

    let start = bv_offset.checked_add(acc_offset).ok_or_else(|| "accessor offset overflow".to_string())?;
    let end = bv_offset.checked_add(bv_len).ok_or_else(|| "bufferView length overflow".to_string())?;
    if start > end || end > bin.len() {
        return Err("glTF bufferView out of BIN bounds".to_string());
    }
    Ok((&bin[start..end], count, stride, comp_type))
}

fn validate_accessor_bounds(slice_len: usize, count: usize, stride: usize, elem: usize) -> Result<(), String> {
    if count == 0 {
        return Ok(());
    }
    let last_offset = (count - 1)
        .checked_mul(stride)
        .ok_or_else(|| "glTF accessor stride overflow".to_string())?;
    let required = last_offset
        .checked_add(elem)
        .ok_or_else(|| "glTF accessor byte length overflow".to_string())?;
    if required > slice_len {
        return Err("glTF accessor count exceeds bufferView bounds".to_string());
    }
    Ok(())
}

fn read_vec3_accessor(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<Vec3>, String> {
    let (slice, count, stride_raw, comp_type) = accessor_slice(root, bin, acc_idx)?;
    if comp_type != 5126 {
        return Err("only FLOAT (5126) VEC3 attributes are supported".to_string());
    }
    let stride = if stride_raw == 0 { 12 } else { stride_raw.max(12) };
    validate_accessor_bounds(slice.len(), count, stride, 12)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i.checked_mul(stride).ok_or_else(|| "VEC3 stride overflow".to_string())?;
        let end = base.checked_add(12).ok_or_else(|| "VEC3 offset overflow".to_string())?;
        if end > slice.len() {
            return Err("VEC3 accessor truncated".to_string());
        }
        let x = read_f32_le(slice, base)?;
        let y = read_f32_le(slice, base + 4)?;
        let z = read_f32_le(slice, base + 8)?;
        out.push(Vec3::new(x, y, z).sanitize());
    }
    Ok(out)
}

fn read_vec2_accessor(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<Vec2>, String> {
    let (slice, count, stride_raw, comp_type) = accessor_slice(root, bin, acc_idx)?;
    if comp_type != 5126 {
        return Err("only FLOAT (5126) VEC2 attributes are supported".to_string());
    }
    let stride = if stride_raw == 0 { 8 } else { stride_raw.max(8) };
    validate_accessor_bounds(slice.len(), count, stride, 8)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i.checked_mul(stride).ok_or_else(|| "VEC2 stride overflow".to_string())?;
        let end = base.checked_add(8).ok_or_else(|| "VEC2 offset overflow".to_string())?;
        if end > slice.len() {
            return Err("VEC2 accessor truncated".to_string());
        }
        let u = finite_or(read_f32_le(slice, base)?, 0.0);
        let v = finite_or(read_f32_le(slice, base + 4)?, 0.0);
        out.push(Vec2::new(u, v));
    }
    Ok(out)
}

fn read_index_accessor(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>, String> {
    let (slice, count, stride_raw, comp_type) = accessor_slice(root, bin, acc_idx)?;
    let elem = match comp_type {
        5121 => 1usize,
        5123 => 2usize,
        5125 => 4usize,
        _ => return Err(format!("unsupported glTF index componentType {comp_type}")),
    };
    let stride = if stride_raw == 0 { elem } else { stride_raw.max(elem) };
    validate_accessor_bounds(slice.len(), count, stride, elem)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i.checked_mul(stride).ok_or_else(|| "index stride overflow".to_string())?;
        let end = base.checked_add(elem).ok_or_else(|| "index offset overflow".to_string())?;
        if end > slice.len() {
            return Err("index accessor truncated".to_string());
        }
        let val = match comp_type {
            5121 => u32::from(slice[base]),
            5123 => u32::from(u16::from_le_bytes([slice[base], slice[base + 1]])),
            5125 => read_u32_le(slice, base)?,
            _ => 0,
        };
        out.push(val);
    }
    Ok(out)
}

fn parse_glb_material(root: &Value, primitive: &Value) -> GlbMaterialInfo {
    let mut info = GlbMaterialInfo::default();
    let Some(mat_idx) = primitive.get("material").and_then(Value::as_u64) else {
        return info;
    };
    let Some(mat) = root.get("materials").and_then(Value::as_array).and_then(|a| a.get(mat_idx as usize)) else {
        return info;
    };
    if let Some(name) = mat.get("name").and_then(Value::as_str)
        && !name.is_empty()
    {
        info.name = name.to_string();
    }
    if let Some(pbr) = mat.get("pbrMetallicRoughness") {
        if let Some(arr) = pbr.get("baseColorFactor").and_then(Value::as_array)
            && arr.len() >= 3
        {
            info.albedo = [
                clamp01(arr[0].as_f64().unwrap_or(0.76) as f32),
                clamp01(arr[1].as_f64().unwrap_or(0.72) as f32),
                clamp01(arr[2].as_f64().unwrap_or(0.68) as f32),
            ];
        }
        if let Some(m) = pbr.get("metallicFactor").and_then(Value::as_f64) {
            info.metallic = clamp01(m as f32);
        }
        if let Some(r) = pbr.get("roughnessFactor").and_then(Value::as_f64) {
            info.roughness = clamp01(r as f32);
        }
    }
    if let Some(arr) = mat.get("emissiveFactor").and_then(Value::as_array)
        && arr.len() >= 3
    {
        info.emissive = [
            clamp01(arr[0].as_f64().unwrap_or(0.0) as f32),
            clamp01(arr[1].as_f64().unwrap_or(0.0) as f32),
            clamp01(arr[2].as_f64().unwrap_or(0.0) as f32),
        ];
    }
    info
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| "unexpected EOF reading u32".to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> Result<f32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| "unexpected EOF reading f32".to_string())?;
    Ok(f32::from_le_bytes(bytes))
}
