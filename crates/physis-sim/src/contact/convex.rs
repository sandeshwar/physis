//! Choose the narrow-phase solver once per solid pair, caching data shared
//! by its substeps. With fixed, convex shapes we can precompute projection
//! intervals for face normals and edge cross products. Otherwise pass the
//! original boundaries to the surface solver, including for large hulls.

use super::surface::{self, Point, Solid};
use super::{Body, Shape, V, cross, dot, norm, rotate, scale, sub};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Looks at one pair to remember. Sweeps come back to the same few places.
const LOOKS: usize = 2;

pub(super) struct Pairs(HashMap<(usize, usize), Pair>);

impl std::fmt::Debug for Pairs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Pairs").field(&self.0.len()).finish()
    }
}

pub(super) struct Pair {
    slabs: Vec<Slab>,
    pub(super) solids: Option<[Arc<Solid>; 2]>,
    /// The last looks at the surfaces, the newest one first.
    looks: Mutex<Vec<Look>>,
}

/// Where the surfaces touched when the bodies were at a place. Sweeps often come back
/// to bodies that have not moved since.
struct Look {
    places: [([f64; 3], [f64; 4]); 2],
    reach: [f64; 2],
    points: Vec<Point>,
}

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
    fn new(body: &Body) -> Option<Self> {
        if body.mesh_rotation_enabled() {
            return None;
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
                mesh.validate_solid().ok()?;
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
                    return None;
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
                        return None;
                    }
                    push_unique(&mut normals, normal);
                    for e in [sub(a, b), sub(b, c), sub(c, a)] {
                        push_unique(&mut edges, direction(e));
                    }
                }
            }
            _ => unreachable!("polytope contacts only"),
        }
        Some(Self {
            vertices,
            normals,
            edges,
        })
    }
}

impl Pairs {
    pub(super) fn new(bodies: &[Body], size: &mut f64) -> Result<Self, String> {
        let mut pairs = HashMap::new();
        let mut cache: HashMap<usize, Option<Polytope>> = HashMap::new();
        let mut surfaces: HashMap<usize, Arc<Solid>> = HashMap::new();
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
                        slot.insert(Polytope::new(&bodies[index]));
                    }
                }
                let key = (i.min(j), i.max(j));
                if let (Some(x), Some(y)) = (&cache[&key.0], &cache[&key.1])
                    && let Some(pair) = Pair::new(x, y, size)?
                {
                    pairs.insert(key, pair);
                    continue;
                }
                for index in [i, j] {
                    if let std::collections::hash_map::Entry::Vacant(slot) = surfaces.entry(index) {
                        slot.insert(Arc::new(Solid::new(&bodies[index])?));
                    }
                }
                let solids = [key.0, key.1].map(|id| Arc::clone(&surfaces[&id]));
                *size = size.min(0.5 * (solids[0].feature + solids[1].feature));
                pairs.insert(
                    key,
                    Pair {
                        slabs: Vec::new(),
                        solids: Some(solids),
                        looks: Mutex::default(),
                    },
                );
            }
        }
        Ok(Self(pairs))
    }
    pub(super) fn get(&self, i: usize, j: usize) -> Option<&Pair> {
        self.0.get(&(i, j))
    }
}

impl Pair {
    fn new(a: &Polytope, b: &Polytope, size: &mut f64) -> Result<Option<Self>, String> {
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
                return Ok(None);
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
        Ok(Some(Self {
            slabs,
            solids: None,
            looks: Mutex::default(),
        }))
    }

    /// Where the surfaces touch, or nothing for a pair without them. See
    /// [`surface::contacts`], which this only asks if the bodies have moved.
    pub(super) fn contacts(
        &self,
        a: &Body,
        b: &Body,
        reach: f64,
        graze: f64,
    ) -> Result<Vec<Point>, String> {
        let Some(solids) = &self.solids else {
            return Ok(Vec::new());
        };
        let places = [a, b].map(|body| (body.position, body.orientation));
        // A look is stored whole, so a thread that failed left nothing half done.
        let looks = || self.looks.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(look) = looks()
            .iter()
            .find(|look| look.places == places && look.reach == [reach, graze])
        {
            return Ok(look.points.clone());
        }
        let points = surface::contacts(solids, a, b, reach, graze)?;
        let mut looks = looks();
        looks.truncate(LOOKS - 1);
        let look = Look {
            places,
            reach: [reach, graze],
            points: points.clone(),
        };
        looks.insert(0, look);
        Ok(points)
    }

    /// For delta = position_a - position_b, all low <= delta·axis <= high
    /// must hold. The closest endpoint gives the minimum separating move.
    pub(super) fn overlap(&self, delta: V) -> (V, f64) {
        let mut result = ([0.; 3], f64::INFINITY);
        for slab in &self.slabs {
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
