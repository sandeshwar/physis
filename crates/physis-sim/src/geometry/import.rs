//! Geometry-only file readers. All counts are checked against the supplied
//! data before use, including the binary STL count in the 84-byte header.
use super::{Face, Mesh, Point, cross, dot, finite, norm, sub, unit};
use std::{collections::HashMap, fs, path::Path};

impl Mesh {
    /// Read an OBJ or STL selected by filename extension.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match ext.as_str() {
            "obj" => Self::from_obj(&fs::read_to_string(path).map_err(|e| e.to_string())?),
            "stl" => Self::from_stl(&fs::read(path).map_err(|e| e.to_string())?),
            _ => Err("expected an .obj or .stl mesh".into()),
        }
    }

    /// Read triangular or strictly convex planar polygonal OBJ faces.
    /// Supports relative indices and v/vt/vn references to existing
    /// vertices. Texture, normal and grouping data are ignored. Triangulate
    /// concave polygons in the authoring tool before export.
    pub fn from_obj(text: &str) -> Result<Self, String> {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default();
            let mut words = line.split_whitespace();
            let Some(kind) = words.next() else {
                continue;
            };
            let fail = |msg: &str| format!("OBJ line {}: {msg}", line_no + 1);
            match kind {
                "v" => {
                    let mut p = coords(&mut words).map_err(fail)?;
                    if let Some(weight) = words.next() {
                        let w = weight
                            .parse::<f64>()
                            .map_err(|_| fail("invalid vertex weight"))?;
                        if !w.is_finite() || w == 0. || words.next().is_some() {
                            return Err(fail("expected x y z and optional nonzero weight"));
                        }
                        p = p.map(|x| x / w);
                    }
                    vertices.push(p);
                }
                "f" => {
                    let face = words
                        .map(|word| {
                            let mut parts = word.split('/');
                            let raw = parts
                                .next()
                                .unwrap_or_default()
                                .parse::<isize>()
                                .map_err(|_| fail("invalid vertex index"))?;
                            let rest: Vec<_> = parts.collect();
                            if rest.len() > 2
                                || rest.last() == Some(&"")
                                || rest
                                    .iter()
                                    .any(|x| !x.is_empty() && x.parse::<isize>().unwrap_or(0) == 0)
                            {
                                return Err(fail("invalid face reference"));
                            }
                            let index = if raw < 0 {
                                vertices.len().checked_sub(raw.unsigned_abs())
                            } else {
                                (raw as usize).checked_sub(1)
                            };
                            index
                                .filter(|&i| i < vertices.len())
                                .ok_or_else(|| fail("vertex index out of range"))
                        })
                        .collect::<Result<Vec<usize>, _>>()?;
                    triangulate(&vertices, &face, &mut triangles).map_err(fail)?;
                }
                "vt" | "vn" | "g" | "o" | "s" | "mtllib" | "usemtl" => {}
                other => return Err(fail(&format!("unsupported OBJ directive {other}"))),
            }
        }
        Self::new(vertices, triangles)
    }

    /// Read ASCII or little-endian binary STL. Vertices at identical
    /// coordinates are welded, including signed zero. No gap filling or
    /// tolerance-based snapping is performed.
    pub fn from_stl(data: &[u8]) -> Result<Self, String> {
        let mut index = HashMap::<[u64; 3], usize>::new();
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut add = |face: [Point; 3]| {
            triangles.push(face.map(|p| {
                let key = p.map(|x| if x == 0. { 0 } else { x.to_bits() });
                *index.entry(key).or_insert_with(|| {
                    vertices.push(p);
                    vertices.len() - 1
                })
            }));
        };
        // A binary STL header may also begin with "solid".
        if data.len() >= 84
            && data[84..].len().is_multiple_of(50)
            && u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize
                == data[84..].len() / 50
        {
            for rec in data[84..].chunks_exact(50) {
                let point = |i: usize| {
                    std::array::from_fn(|j| {
                        let off = i * 12 + j * 4;
                        f32::from_le_bytes(rec[off..off + 4].try_into().unwrap()) as f64
                    })
                };
                if !finite(point(0)) {
                    return Err("non-finite STL normal".into());
                }
                add([point(1), point(2), point(3)]);
            }
        } else {
            let text =
                std::str::from_utf8(data).map_err(|_| "invalid STL encoding or binary length")?;
            ascii_stl(text, add)?;
        }
        Self::new(vertices, triangles)
    }
}

fn coords(words: &mut std::str::SplitWhitespace<'_>) -> Result<Point, &'static str> {
    let mut p = [0.; 3];
    for x in &mut p {
        *x = words
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or("expected three coordinates")?;
    }
    if finite(p) {
        Ok(p)
    } else {
        Err("expected finite coordinates")
    }
}

fn triangulate(v: &[Point], face: &[usize], out: &mut Vec<Face>) -> Result<(), &'static str> {
    if face.len() < 3 {
        return Err("a face needs three or more vertices");
    }
    let a = v[face[0]];
    if face.len() > 3 {
        let normal =
            unit(cross(sub(v[face[1]], a), sub(v[face[2]], a))).ok_or("degenerate face")?;
        let span = face.iter().map(|&i| norm(sub(v[i], a))).fold(0., f64::max);
        for (i, &idx) in face.iter().enumerate() {
            let b = v[idx];
            if dot(normal, sub(b, a)).abs() > 1e-10 * span {
                return Err("non-planar face, triangulate before export");
            }
            // All other corners must lie on the interior side of each
            // edge. This rejects concavities and self-crossing polygons.
            let next = (i + 1) % face.len();
            let e = sub(v[face[next]], b);
            for (j, &vertex) in face.iter().enumerate() {
                if i != j && j != next && dot(cross(e, sub(v[vertex], b)), normal) <= 0. {
                    return Err("expected strictly convex face, triangulate before export");
                }
            }
        }
    }
    for pair in face[1..].windows(2) {
        out.push([face[0], pair[0], pair[1]]);
    }
    Ok(())
}

fn ascii_stl(text: &str, mut add: impl FnMut([Point; 3])) -> Result<(), String> {
    let mut lines = text.lines().map(str::trim).filter(|s| !s.is_empty());
    let mut in_solid = false;
    let point = |line: &str, prefix: &[&str]| -> Result<Point, String> {
        let mut words = line.split_whitespace();
        for &key in prefix {
            if words.next() != Some(key) {
                return Err(format!("expected STL {}", prefix.join(" ")));
            }
        }
        let xyz = coords(&mut words)?;
        if words.next().is_some() {
            return Err("extra STL coordinate".into());
        }
        Ok(xyz)
    };
    while let Some(line) = lines.next() {
        match line.split_whitespace().next() {
            Some("solid") if !in_solid => in_solid = true,
            Some("endsolid") if in_solid => in_solid = false,
            Some("facet") if in_solid => {
                point(line, &["facet", "normal"])?;
                if !lines
                    .next()
                    .is_some_and(|line| line.split_whitespace().eq(["outer", "loop"]))
                {
                    return Err("expected STL outer loop".into());
                }
                let mut face = [[0.; 3]; 3];
                for p in &mut face {
                    *p = point(lines.next().ok_or("missing STL vertex")?, &["vertex"])?;
                }
                if lines.next() != Some("endloop") || lines.next() != Some("endfacet") {
                    return Err("invalid STL facet".into());
                }
                add(face);
            }
            _ => return Err("invalid STL record".into()),
        }
    }
    if in_solid {
        return Err("missing endsolid".into());
    }
    Ok(())
}
