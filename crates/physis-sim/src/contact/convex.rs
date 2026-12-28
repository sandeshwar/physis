//! Fixed-orientation polytope pairs. Precompute projection intervals for
//! each face normal and each cross product of edges. Only the relative
//! translation changes during flight, bisection or position projection.

use super::{Body, Shape, V, cross, dot, norm, rotate, scale, sub};
use std::collections::HashMap;

pub(super) struct Pairs(HashMap<(usize, usize), Pair>);

pub(super) struct Pair(Vec<Slab>);

struct Slab {
    axis: V,
    low: f64,
    high: f64,
}

struct Polytope {
    vertices: Vec<V>,
    normals: Vec<V>,
    edges: Vec<V>,
}

fn project(vertices: &[V], axis: V) -> (f64, f64) {
    vertices
        .iter()
        .map(|&p| dot(p, axis))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        })
}

fn direction(x: V) -> V {
    let length = norm(x);
    x.map(|v| v / length)
}

fn push_unique(axes: &mut Vec<V>, n: V) {
    if !axes
        .iter()
        .any(|&axis| norm(cross(axis, n)) <= 128. * f64::EPSILON)
    {
        axes.push(n);
    }
}

impl Polytope {
    fn new(body: &Body) -> Result<Self, String> {
        if body.mesh_inertia.is_some() {
            return Err("mesh-to-box and mesh-to-mesh contacts require locked rotation".into());
        }
        let mut vertices = Vec::new();
        let mut normals = Vec::new();
        let mut edges = Vec::new();
        match &body.shape {
            Shape::Cuboid { half_extents: h } => {
                for k in 0..8 {
                    vertices.push(std::array::from_fn(|i| {
                        if k & (1 << i) == 0 { -h[i] } else { h[i] }
                    }));
                }
                normals = vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
                edges = normals.clone();
            }
            Shape::Mesh(mesh) => {
                mesh.validate_solid().map_err(|e| {
                    format!(
                        "mesh-to-box and mesh-to-mesh contacts require closed convex solids: {e}"
                    )
                })?;
                let mut used = vec![false; mesh.vertices().len()];
                for &i in mesh.triangles().iter().flatten() {
                    if !used[i] {
                        vertices.push(rotate(body.orientation, mesh.vertices()[i]));
                        used[i] = true;
                    }
                }
                // This direct SAT reference path is for modest convex hulls.
                // Do not accidentally run a quadratic search on a visual mesh.
                if vertices.len().saturating_mul(mesh.triangles().len()) > 1_000_000 {
                    return Err("convex mesh contact exceeds the face/vertex work limit, use a simpler hull".into());
                }
                let (lo, hi) = mesh.bounds();
                let tolerance = 256. * f64::EPSILON * norm(sub(hi, lo));
                for &face in mesh.triangles() {
                    let [a, b, c] = face.map(|i| rotate(body.orientation, mesh.vertices()[i]));
                    let normal = direction(cross(sub(b, a), sub(c, a)));
                    // Every face of a convex solid is a supporting plane.
                    let (lo, hi) = project(&vertices, normal);
                    let plane = dot(a, normal);
                    if !plane.is_finite() || (plane - lo > tolerance && hi - plane > tolerance) {
                        return Err(
                            "mesh-to-box and mesh-to-mesh contacts require convex solids".into(),
                        );
                    }
                    push_unique(&mut normals, normal);
                    for e in [sub(a, b), sub(b, c), sub(c, a)] {
                        push_unique(&mut edges, direction(e));
                    }
                }
            }
            _ => unreachable!("polytope contacts only"),
        }
        Ok(Self {
            vertices,
            normals,
            edges,
        })
    }
}

impl Pairs {
    pub(super) fn new(bodies: &[Body], size: &mut f64) -> Result<Self, String> {
        let mut pairs = HashMap::new();
        let mut cache: HashMap<usize, Polytope> = HashMap::new();
        for (i, a) in bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| matches!(b.shape, Shape::Mesh(_)))
        {
            for (j, b) in bodies.iter().enumerate() {
                if (a.mass == 0. && b.mass == 0.)
                    || !matches!(b.shape, Shape::Mesh(_) | Shape::Cuboid { .. })
                    || (matches!(b.shape, Shape::Mesh(_)) && i >= j)
                {
                    continue;
                }
                for index in [i, j] {
                    if let std::collections::hash_map::Entry::Vacant(slot) = cache.entry(index) {
                        slot.insert(Polytope::new(&bodies[index])?);
                    }
                }
                let key = (i.min(j), i.max(j));
                let pair = Pair::new(&cache[&key.0], &cache[&key.1], size)?;
                pairs.insert(key, pair);
            }
        }
        Ok(Self(pairs))
    }
    pub(super) fn get(&self, i: usize, j: usize) -> Option<&Pair> {
        self.0.get(&(i, j))
    }
}

impl Pair {
    fn new(a: &Polytope, b: &Polytope, size: &mut f64) -> Result<Self, String> {
        let mut slabs = Vec::new();
        let axes = a.normals.iter().chain(&b.normals).copied().chain(
            a.edges
                .iter()
                .flat_map(|&u| b.edges.iter().map(move |&v| cross(u, v)))
                .filter(|&n| norm(n) > 128. * f64::EPSILON)
                .map(direction),
        );
        let count = a.vertices.len() + b.vertices.len();
        for axis in axes {
            if slabs.len() >= 16_777_216 / count {
                return Err(
                    "convex contact exceeds the projection work limit, use simpler hulls".into(),
                );
            }
            let (amin, amax) = project(&a.vertices, axis);
            let (bmin, bmax) = project(&b.vertices, axis);
            let (low, high) = (bmin - amax, bmax - amin);
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err("invalid convex projection".into());
            }
            *size = size.min((high - low) * 0.5);
            slabs.push(Slab { axis, low, high });
        }
        Ok(Self(slabs))
    }

    /// For delta = position_a - position_b, all low <= delta·axis <= high
    /// must hold. The closest endpoint gives the minimum separating move.
    pub(super) fn overlap(&self, delta: V) -> (V, f64) {
        let mut result = ([0.; 3], f64::INFINITY);
        for slab in &self.0 {
            let center = dot(delta, slab.axis);
            let (d0, d1) = (center - slab.low, slab.high - center);
            if d0 < result.1 {
                result = (scale(slab.axis, -1.), d0);
            }
            if d1 < result.1 {
                result = (slab.axis, d1);
            }
            if result.1 < 0. {
                break;
            }
        }
        result
    }
}
