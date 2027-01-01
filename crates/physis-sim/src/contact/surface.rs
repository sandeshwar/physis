//! Closed, possibly concave solids. Work on their actual boundary, without a
//! convex hull or a voxel approximation. At first touch, a separating direction
//! supports a vertex against a face, or two edges against one another. Test
//! these local features only on intersecting triangle pairs. In particular,
//! coincident supporting planes across the mouth of a cavity are not a hit.

use super::{Body, Mesh, Shape, V, add, cross, dot, norm, rotate, scale, sub, unrotate};
use std::{collections::HashMap, sync::Arc};

#[derive(Clone, Copy)]
pub(super) struct Point {
    pub(super) normal: V, // B towards A
    pub(super) position: V,
    pub(super) depth: f64,
}

impl Point {
    fn repeats(&self, other: &Self, tol: f64) -> bool {
        norm(sub(self.position, other.position)) <= tol
            && dot(self.normal, other.normal) > 1. - 1e-12
    }

    // Whether this part of one solid stays in the other one after they move apart at
    // another point, and by `tol` more.
    fn still_inside(&self, way: &Self, tol: f64, a: &Pose, b: &Pose) -> Result<bool, String> {
        let shift = scale(way.normal, way.depth + tol);
        let half = scale(self.normal, 0.5 * self.depth);
        Ok(b.contains(add(sub(self.position, half), shift))?
            || a.contains(sub(add(self.position, half), shift))?)
    }
}

struct Face {
    ids: [usize; 3],
    normal: V,
    // For each convex edge, the opposite vertex of its second triangle.
    // Flat triangulation diagonals and reentrant edges cannot support a hit.
    across: [Option<usize>; 3],
    // Which connected part of the boundary this face belongs to.
    shell: usize,
}

pub(super) struct Solid {
    mesh: Arc<Mesh>,
    faces: Vec<Face>,
    neighbours: Vec<Vec<usize>>,
    roots: Vec<usize>,
    // For each connected part of the boundary, whether it encloses a convex solid.
    convex: Vec<bool>,
    span: f64,
    pub(super) feature: f64,
}

fn box_mesh(h: V) -> Result<Mesh, String> {
    let vertices = (0..8)
        .map(|k| std::array::from_fn(|i| if k & (1 << i) == 0 { -h[i] } else { h[i] }))
        .collect();
    let triangles = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ]
    .into_iter()
    .flat_map(|[a, b, c, d]| [[a, b, c], [c, d, a]])
    .collect();
    Mesh::new(vertices, triangles)
}

// Whether all corners of these faces lie behind each of them.
fn is_convex(vertices: &[V], faces: &[Face], shell: &[usize], span: f64) -> bool {
    let mut corners: Vec<usize> = shell.iter().flat_map(|&id| faces[id].ids).collect();
    corners.sort_unstable();
    corners.dedup();
    // A large mesh is rarely convex, and the test would take long.
    if corners.len().saturating_mul(shell.len()) > 1_000_000 {
        return false;
    }
    shell.iter().all(|&id| {
        let Face { ids, normal, .. } = &faces[id];
        let plane = dot(*normal, vertices[ids[0]]);
        corners
            .iter()
            .all(|&k| dot(*normal, vertices[k]) - plane <= 256. * f64::EPSILON * span)
    })
}

impl Solid {
    pub(super) fn new(body: &Body) -> Result<Self, String> {
        let mesh = match &body.shape {
            Shape::Mesh(m) => Arc::clone(m),
            Shape::Cuboid { half_extents } => Arc::new(box_mesh(*half_extents)?),
            _ => unreachable!("solid pairs only"),
        };
        mesh.validate_solid().map_err(|e| {
            format!("mesh-to-box and mesh-to-mesh contacts require closed solids: {e}")
        })?;
        let (lo, hi) = mesh.bounds();
        let span = norm(sub(hi, lo));
        let vertices = mesh.vertices();
        let mut feature = sub(hi, lo).into_iter().fold(span, f64::min);
        let mut neighbours = vec![Vec::new(); vertices.len()];
        let mut adjacent = HashMap::new();
        let mut faces = Vec::with_capacity(mesh.triangles().len());
        for (index, &ids) in mesh.triangles().iter().enumerate() {
            let [a, b, c] = ids.map(|i| vertices[i]);
            let n = cross(sub(b, a), sub(c, a));
            let normal = scale(n, norm(n).recip());
            faces.push(Face {
                ids,
                normal,
                across: [None; 3],
                shell: 0,
            });
            for k in 0..3 {
                let (i, j) = (ids[k], ids[(k + 1) % 3]);
                neighbours[i].push(j);
                adjacent.insert((i, j), (index, ids[(k + 2) % 3]));
            }
        }

        // Consistency of winding is checked by validate_solid. Determine its
        // sign once per connected shell using the same odd-even fill rule as
        // Mesh::contains. An inner cavity and an inverted file both work.
        let mut seen = vec![false; faces.len()];
        let mut roots = Vec::new();
        let mut convex = Vec::new();
        for index in 0..faces.len() {
            if seen[index] {
                continue;
            }
            let face = &faces[index];
            roots.push(face.ids[0]);
            let [a, b, c] = face.ids.map(|i| vertices[i]);
            let center = add(a, scale(add(sub(b, a), sub(c, a)), 1. / 3.));
            let probe = scale(face.normal, 1024. * f64::EPSILON * span);
            let sign = if mesh.contains(add(center, probe))? {
                -1.
            } else {
                1.
            };
            let mut shell = Vec::new();
            let mut stack = vec![index];
            while let Some(id) = stack.pop() {
                if seen[id] {
                    continue;
                }
                seen[id] = true;
                shell.push(id);
                let face = &mut faces[id];
                face.normal = scale(face.normal, sign);
                face.shell = convex.len();
                for k in 0..3 {
                    let (i, j) = (face.ids[k], face.ids[(k + 1) % 3]);
                    let &(other, opposite) = adjacent.get(&(j, i)).ok_or("open solid edge")?;
                    stack.push(other);
                    let distance = dot(face.normal, sub(vertices[opposite], vertices[i]));
                    if distance < -128. * f64::EPSILON * span {
                        face.across[k] = Some(opposite);
                        feature = feature.min(norm(sub(vertices[i], vertices[j])));
                    }
                }
                if sign < 0. {
                    // Keep edge directions consistent with the physical
                    // normal used by the barycentric half-space tests.
                    face.ids.swap(1, 2);
                    face.across.swap(0, 2);
                }
            }
            convex.push(is_convex(vertices, &faces, &shell, span));
        }
        Ok(Self {
            mesh,
            faces,
            neighbours,
            roots,
            convex,
            span,
            feature,
        })
    }
}

struct Triangle {
    id: usize,
    normal: V,
    low: V,
    high: V,
}

struct Pose<'a> {
    solid: &'a Solid,
    body: &'a Body,
    vertices: Vec<V>,
    low: V,
    high: V,
}

impl<'a> Pose<'a> {
    fn new(solid: &'a Solid, body: &'a Body) -> Result<Self, String> {
        let vertices: Vec<_> = solid
            .mesh
            .vertices()
            .iter()
            .map(|&v| body.world_point(v))
            .collect();
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for vertex in &vertices {
            if !vertex.iter().all(|v| v.is_finite()) {
                return Err("non-finite mesh contact bounds".into());
            }
            for k in 0..3 {
                low[k] = low[k].min(vertex[k]);
                high[k] = high[k].max(vertex[k]);
            }
        }
        Ok(Self {
            solid,
            body,
            vertices,
            low,
            high,
        })
    }

    fn contains(&self, point: V) -> Result<bool, String> {
        if (0..3).any(|k| point[k] < self.low[k] || self.high[k] < point[k]) {
            return Ok(false);
        }
        let inside = unrotate(self.body.orientation, sub(point, self.body.position));
        self.solid.mesh.contains(inside)
    }

    // The triangles that come closer than `near` to a box, from left to right.
    fn triangles(&self, [from, to]: [V; 2], near: f64) -> Vec<Triangle> {
        let mut triangles = Vec::new();
        for (id, face) in self.solid.faces.iter().enumerate() {
            let [a, b, c] = face.ids.map(|i| self.vertices[i]);
            let low: V = std::array::from_fn(|k| a[k].min(b[k]).min(c[k]));
            let high: V = std::array::from_fn(|k| a[k].max(b[k]).max(c[k]));
            if (0..3).any(|k| high[k] + near < from[k] || to[k] + near < low[k]) {
                continue;
            }
            triangles.push(Triangle {
                id,
                normal: rotate(self.body.orientation, face.normal),
                low,
                high,
            });
        }
        triangles.sort_unstable_by(|a, b| a.low[0].total_cmp(&b.low[0]).then(a.id.cmp(&b.id)));
        triangles
    }

    // After ruling out boundary intersections a single vertex per connected
    // component suffices to detect complete enclosure.
    fn contained(&self, other: &Pose, sign: f64) -> Result<Option<Point>, String> {
        for &root in &self.solid.roots {
            let position = self.vertices[root];
            if (0..3).any(|k| position[k] < other.low[k] || other.high[k] < position[k]) {
                continue;
            }
            let q = unrotate(other.body.orientation, sub(position, other.body.position));
            if other.solid.mesh.contains(q)? {
                let hit = other
                    .solid
                    .mesh
                    .closest_point(q)
                    .ok_or("invalid solid distance")?;
                let outward = if hit.distance > 0. {
                    scale(sub(hit.point, q), 1. / hit.distance)
                } else {
                    other.solid.faces[hit.triangle].normal
                };
                return Ok(Some(Point {
                    normal: scale(rotate(other.body.orientation, outward), sign),
                    position,
                    depth: hit.distance,
                }));
            }
        }
        Ok(None)
    }

    fn patch(&self, t: &Triangle) -> Patch<'_> {
        let face = &self.solid.faces[t.id];
        let p = face.ids.map(|i| self.vertices[i]);
        let edges = std::array::from_fn(|i| sub(p[(i + 1) % 3], p[i]));
        Patch {
            points: p,
            edges,
            face,
            normal: t.normal,
            pose: self,
        }
    }
}

struct Patch<'a> {
    points: [V; 3],
    edges: [V; 3],
    face: &'a Face,
    normal: V,
    pose: &'a Pose<'a>,
}

impl Patch<'_> {
    // Complete triangle SAT, including the in-plane axes needed for
    // coplanar triangles. A box overlap alone never establishes contact.
    fn intersects(&self, other: &Self, tol: f64) -> bool {
        let origin = self.points[0];
        let separates = |axis: V| {
            let project = |p: [V; 3]| {
                let [a, b, c] = p.map(|x| dot(sub(x, origin), axis));
                (a.min(b).min(c), a.max(b).max(c))
            };
            let (a0, a1) = project(self.points);
            let (b0, b1) = project(other.points);
            let slack = tol * dot(axis, axis).sqrt();
            a1 + slack < b0 || b1 + slack < a0
        };
        if separates(self.normal) || separates(other.normal) {
            return false;
        }
        for i in 0..3 {
            if separates(cross(self.normal, self.edges[i]))
                || separates(cross(other.normal, other.edges[i]))
            {
                return false;
            }
            for e in other.edges {
                if separates(cross(self.edges[i], e)) {
                    return false;
                }
            }
        }
        true
    }

    fn vertices_against(&self, other: &Self, sign: f64, set: &mut Manifold) {
        let n = other.normal;
        for (k, &p) in self.points.iter().enumerate() {
            let depth = dot(n, sub(other.points[0], p));
            if !set.accepts(depth) {
                continue;
            }
            // Require a local supporting plane at this vertex and an actual
            // point in the opposing triangle, not just its infinite plane.
            if self.pose.solid.neighbours[self.face.ids[k]]
                .iter()
                .any(|&id| dot(n, sub(self.pose.vertices[id], p)) < -set.tol)
            {
                continue;
            }
            let q = add(p, scale(n, depth));
            if (0..3).all(|i| {
                let edge = other.edges[i];
                dot(n, cross(edge, sub(q, other.points[i]))) >= -set.tol * norm(edge)
            }) {
                set.push(Point {
                    position: add(p, scale(n, 0.5 * depth)),
                    normal: scale(n, sign),
                    depth,
                });
            }
        }
    }

    fn supports(&self, i: usize, n: V, tol: f64) -> bool {
        self.face.across[i].is_some_and(|id| {
            let p = self.points[i];
            [self.points[(i + 2) % 3], self.pose.vertices[id]]
                .into_iter()
                .all(|v| dot(n, sub(v, p)) >= -tol)
        })
    }

    fn edges_against(&self, other: &Self, set: &mut Manifold) {
        for i in 0..3 {
            if self.face.across[i].is_none() {
                continue;
            }
            let u = self.edges[i];
            for j in 0..3 {
                if other.face.across[j].is_none() {
                    continue;
                }
                let v = other.edges[j];
                let axis = cross(u, v);
                let length = norm(axis);
                // Parallel edges have vertex/face witnesses instead.
                if length <= 128. * f64::EPSILON * norm(u) * norm(v) {
                    continue;
                }
                let mut n = scale(axis, 1. / length);
                if !self.supports(i, n, set.tol) {
                    n = scale(n, -1.);
                }
                if !self.supports(i, n, set.tol) || !other.supports(j, scale(n, -1.), set.tol) {
                    continue;
                }
                let delta = sub(other.points[j], self.points[i]);
                let depth = dot(n, delta);
                if !set.accepts(depth) {
                    continue;
                }
                // Closest points on the infinite lines must both be on the
                // finite edges. The shared lever point preserves angular
                // momentum even for a slightly penetrated contact.
                let den = dot(n, axis);
                let s = dot(n, cross(delta, v)) / den;
                let t = dot(n, cross(delta, u)) / den;
                let inside = |f: f64, e: V| (f - f.clamp(0., 1.)).abs() * norm(e) <= set.tol;
                if inside(s, u) && inside(t, v) {
                    let p = add(self.points[i], scale(u, s));
                    set.push(Point {
                        position: add(p, scale(n, 0.5 * depth)),
                        normal: n,
                        depth,
                    });
                }
            }
        }
    }
}

// Keep simultaneous contacts on the nearest separating features. A corner
// can have several independent normals, and a flat support can have several
// lever arms. Repeated triangles must not weight one corner more heavily.
//
// Out of a convex solid, the shortest way frees the other one completely. In a hollow it
// need not: one corner can just touch one side of it while another one is deep in the
// next side. So deeper features are kept there until `free` has looked at them.
struct Manifold {
    tol: f64,
    convex: bool,
    minimum: f64,
    // With the number of the triangle pair that found it.
    hits: Vec<(usize, Point)>,
    pair: usize,
}

impl Manifold {
    fn accepts(&self, depth: f64) -> bool {
        depth >= -self.tol && (!self.convex || depth <= self.minimum + self.tol)
    }
    fn push(&mut self, mut p: Point) {
        p.depth = p.depth.max(0.);
        if p.depth < self.minimum {
            self.minimum = p.depth;
            if self.convex {
                self.hits
                    .retain(|(_, q)| q.depth <= self.minimum + self.tol);
            }
        }
        if !self.hits.iter().any(|(_, q)| q.repeats(&p, self.tol)) {
            self.hits.push((self.pair, p));
        }
    }

    // Keep the nearest features, and those that are still inside after the solids have
    // moved apart at any of the nearer ones.
    fn free(self, a: &Pose, b: &Pose) -> Result<Vec<(usize, Point)>, String> {
        let mut left = self.hits;
        let mut kept: Vec<(usize, Point)> = Vec::new();
        while !left.is_empty() {
            let nearest = left.iter().map(|(_, p)| p.depth).fold(f64::MAX, f64::min);
            let (next, deeper): (Vec<_>, Vec<_>) = left
                .into_iter()
                .partition(|(_, p)| p.depth <= nearest + self.tol);
            left = Vec::new();
            for hit in deeper {
                let mut held = true;
                for (_, way) in &next {
                    held = held && hit.1.still_inside(way, self.tol, a, b)?;
                }
                if held {
                    left.push(hit);
                }
            }
            kept.extend(next);
        }
        Ok(kept)
    }
}

// Two solids can touch at several places, such as the legs of a table. Each has its own
// depth, and the smallest one says nothing about the others. Returns the number of the
// place for each pair of triangles that meet.
//
// Two convex parts meet at one place only. Otherwise the line along which two surfaces
// cut each other leads from one pair of triangles to the next, where one of them changes
// to a neighbour.
fn places(a: &Solid, b: &Solid, pairs: &[[usize; 2]]) -> Vec<usize> {
    let mut leader: Vec<usize> = (0..pairs.len()).collect();
    let mut seen = HashMap::new();
    for (index, &[x, y]) in pairs.iter().enumerate() {
        let (u, v) = (&a.faces[x], &b.faces[y]);
        let mut join = |key: [usize; 3]| {
            let other = *seen.entry(key).or_insert(index);
            let find = |mut k: usize| {
                while leader[k] != k {
                    k = leader[k];
                }
                k
            };
            let (i, j) = (find(other), find(index));
            leader[i.max(j)] = i.min(j);
        };
        if a.convex[u.shell] && b.convex[v.shell] {
            join([0, u.shell, v.shell]);
        } else {
            v.ids.iter().for_each(|&corner| join([1, x, corner]));
            u.ids.iter().for_each(|&corner| join([2, y, corner]));
        }
    }
    // A pair leads only to earlier ones.
    for index in 0..leader.len() {
        leader[index] = leader[leader[index]];
    }
    leader
}

fn around(triangles: &[Triangle]) -> [V; 2] {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for t in triangles {
        for k in 0..3 {
            low[k] = low[k].min(t.low[k]);
            high[k] = high[k].max(t.high[k]);
        }
    }
    [low, high]
}

// Features that are up to `reach` apart also count once the solids touch. They touch
// if they are not more than `graze` apart.
pub(super) fn contacts(
    solids: &[Arc<Solid>; 2],
    a: &Body,
    b: &Body,
    reach: f64,
    graze: f64,
) -> Result<Vec<Point>, String> {
    let a = Pose::new(&solids[0], a)?;
    let b = Pose::new(&solids[1], b)?;
    let tol = (128. * f64::EPSILON * a.solid.span.max(b.solid.span)).max(graze);
    // Bracket the hit to machine precision. Group nearby witnesses only
    // after establishing a true boundary intersection. Otherwise a tiny
    // residual tilt from a previous impact can select just one end of a
    // line of simultaneous contacts on the next bounce.
    let near = (128. * 1024. * f64::EPSILON * a.solid.span.max(b.solid.span))
        .max(tol)
        .max(reach);
    let mut intersecting = false;
    let mut first = 0;
    // Only triangles near the other solid can touch it, and of those only the ones
    // near what is left of it.
    let others = b.triangles([a.low, a.high], near);
    let ours = a.triangles(around(&others), near);
    let mut meeting = Vec::new();
    for (i, x) in ours.iter().enumerate() {
        while first < others.len() && others[first].high[0] + near < x.low[0] {
            first += 1;
        }
        let u = a.patch(x);
        for (j, y) in others.iter().enumerate().skip(first) {
            if y.low[0] > x.high[0] + near {
                break;
            }
            if (0..3).any(|k| y.high[k] + near < x.low[k] || x.high[k] + near < y.low[k]) {
                continue;
            }
            let v = b.patch(y);
            if u.intersects(&v, near) {
                intersecting = intersecting || u.intersects(&v, tol);
                meeting.push([i, j]);
            }
        }
    }
    if !intersecting {
        return Ok(a
            .contained(&b, 1.)?
            .or(b.contained(&a, -1.)?)
            .into_iter()
            .collect());
    }
    let ids: Vec<_> = meeting
        .iter()
        .map(|&[i, j]| [ours[i].id, others[j].id])
        .collect();
    let places = places(a.solid, b.solid, &ids);
    let mut sets: HashMap<usize, Manifold> = HashMap::new();
    for (pair, (&[i, j], &place)) in meeting.iter().zip(&places).enumerate() {
        let (u, v) = (a.patch(&ours[i]), b.patch(&others[j]));
        let set = sets.entry(place).or_insert_with(|| Manifold {
            tol: near,
            convex: a.solid.convex[u.face.shell] && b.solid.convex[v.face.shell],
            minimum: f64::INFINITY,
            hits: Vec::new(),
            pair,
        });
        set.pair = pair;
        u.vertices_against(&v, 1., set);
        v.vertices_against(&u, -1., set);
        u.edges_against(&v, set);
    }
    let mut hits = Vec::new();
    for set in sets.into_values() {
        hits.extend(if set.convex {
            set.hits
        } else {
            set.free(&a, &b)?
        });
    }
    hits.sort_by_key(|(pair, _)| *pair);
    let mut points: Vec<Point> = Vec::with_capacity(hits.len());
    for (_, point) in hits {
        if !points.iter().any(|q| q.repeats(&point, near)) {
            points.push(point);
        }
    }
    if points.is_empty() {
        // If a trial step has already crossed both supports retain a
        // boundary witness so bisection still brackets the first hit.
        // This case is ambiguous for initially interpenetrating solids.
        let mut deepest: Option<Point> = None;
        for &[i, j] in &meeting {
            let (u, v) = (a.patch(&ours[i]), b.patch(&others[j]));
            let point = u
                .points
                .into_iter()
                .min_by(|&p, &q| dot(p, v.normal).total_cmp(&dot(q, v.normal)))
                .unwrap();
            let depth = dot(sub(v.points[0], point), v.normal).max(0.);
            if deepest.is_none_or(|p| p.depth < depth) {
                deepest = Some(Point {
                    position: point,
                    normal: v.normal,
                    depth,
                });
            }
        }
        points.extend(deepest);
    }
    Ok(points)
}
