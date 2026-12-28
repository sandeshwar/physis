//! Clip a solid to both half spaces, sharing every new edge intersection.
use super::{Face, Mesh, Point, along, cross, dot, norm, sub, unit};
use std::collections::{BTreeSet, HashMap};

fn compact(vertices: &[Point], mut faces: Vec<Face>) -> Result<Mesh, String> {
    let mut local = Vec::new();
    let mut ids = vec![usize::MAX; vertices.len()];
    for index in faces.iter_mut().flatten() {
        let id = &mut ids[*index];
        if *id == usize::MAX {
            *id = local.len();
            local.push(vertices[*index]);
        }
        *index = *id;
    }
    let piece = Mesh::new(local, faces)?;
    if piece.shell_count()? != 1 {
        return Err("each cut piece must have one closed shell".into());
    }
    Ok(piece)
}

impl Mesh {
    /// Split a single closed solid at `dot(unit(normal), x) = offset` in
    /// the mesh's coordinate frame. The offset is a signed distance in
    /// metres. Returns the negative and positive halves in that order,
    /// with matching, oppositely wound triangles closing the cut.
    ///
    /// Supports convex shapes and concave shapes whose cross section has
    /// one simple contour visible from the mean of its boundary vertices.
    /// Excludes coplanar triangles, unresolved cuts and self-intersections.
    /// As in [Mesh::validate_solid], the caller must rule out self-intersections.
    pub fn split_by_plane(&self, normal: Point, offset: f64) -> Result<[Self; 2], String> {
        let axis = unit(normal).ok_or("expected a nonzero finite plane normal")?;
        if !offset.is_finite() || self.shell_count()? != 1 {
            return Err("expected one closed shell and finite cutting distance".into());
        }
        let (lo, hi) = self.bounds();
        let tolerance = 128. * f64::EPSILON * norm(sub(hi, lo));
        let mut points = self.vertices.clone();
        let mut distances = vec![0.; points.len()];
        for &i in self.triangles.iter().flatten() {
            let d = dot(axis, points[i]) - offset;
            if !d.is_finite() {
                return Err("cut plane distance outside numerical range".into());
            }
            distances[i] = if d.abs() <= tolerance { 0. } else { d };
        }
        let mut halves = [Vec::new(), Vec::new()];
        let mut intersections = HashMap::new();
        let mut rim = BTreeSet::new();
        for &face in &self.triangles {
            if face.iter().all(|&i| distances[i] == 0.) {
                return Err("cut plane coincides with a triangle".into());
            }
            // Each clipped triangle is at most a quadrilateral. Vertices
            // exactly on the plane belong to both sides.
            let mut polygon = [[0; 4]; 2];
            let mut count = [0; 2];
            for k in 0..3 {
                let i = face[k];
                let j = face[(k + 1) % 3];
                let a = distances[i];
                let b = distances[j];
                for (s, inside) in [a <= 0., a >= 0.].into_iter().enumerate() {
                    if inside {
                        polygon[s][count[s]] = i;
                        count[s] += 1;
                    }
                }
                if (a < 0. && b > 0.) || (a > 0. && b < 0.) {
                    let key = (i.min(j), i.max(j));
                    let cut = *intersections.entry(key).or_insert_with(|| {
                        let q = along(points[i], sub(points[j], points[i]), a / (a - b));
                        points.push(q);
                        points.len() - 1
                    });
                    for s in 0..2 {
                        polygon[s][count[s]] = cut;
                        count[s] += 1;
                    }
                }
            }
            for side in 0..2 {
                let p = &polygon[side][..count[side]];
                if p.len() < 3 {
                    continue;
                }
                for k in 2..p.len() {
                    halves[side].push([p[0], p[k - 1], p[k]]);
                }
                if side == 0 {
                    // Cancel internal in-plane edges. This also handles a
                    // plane through an existing mesh edge or triangulation
                    // diagonal without duplicating its vertices.
                    let on_plane = |v: usize| v >= distances.len() || distances[v] == 0.;
                    for k in 0..p.len() {
                        let (a, b) = (p[k], p[(k + 1) % p.len()]);
                        if on_plane(a) && on_plane(b) && !rim.remove(&(b, a)) {
                            rim.insert((a, b));
                        }
                    }
                }
            }
        }
        if rim.len() < 3 || halves.iter().any(Vec::is_empty) {
            return Err("cut plane must pass through the solid interior".into());
        }
        // A centre fan keeps all collinear boundary subdivisions, ensuring
        // every clipped edge has a matching edge on the cap.
        let mut centre = [0.; 3];
        for (k, &(v, _)) in rim.iter().enumerate() {
            centre = along(centre, sub(points[v], centre), 1. / (k + 1) as f64);
        }
        let mid = points.len();
        points.push(centre);
        let mut winding = 0.;
        for (a, b) in rim {
            let direction = dot(axis, cross(sub(points[a], centre), sub(points[b], centre)));
            if !direction.is_normal() || (winding != 0. && winding != direction.signum()) {
                return Err("cut contour cannot be closed by a single centre fan".into());
            }
            winding = direction.signum();
            halves[0].push([b, a, mid]);
            halves[1].push([a, b, mid]);
        }
        let [negative, positive] = halves;
        Ok([compact(&points, negative)?, compact(&points, positive)?])
    }
}
