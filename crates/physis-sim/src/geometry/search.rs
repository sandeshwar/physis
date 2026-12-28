//! Median-split bounding boxes for distance and ray queries.
use super::{Face, Hit, Mesh, Point, along, cross, dot, norm, sub};

#[derive(Debug, Clone)]
pub(super) struct Node {
    pub low: Point,
    pub high: Point,
    items: Items,
}
#[derive(Debug, Clone)]
enum Items {
    Faces(Vec<usize>),
    Children(Box<[Node; 2]>),
}

impl Node {
    pub fn build(v: &[Point], faces: &[Face], ids: &mut [usize]) -> Self {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for &id in ids.iter() {
            for index in faces[id] {
                for i in 0..3 {
                    low[i] = low[i].min(v[index][i]);
                    high[i] = high[i].max(v[index][i]);
                }
            }
        }
        let items = if ids.len() <= 8 {
            Items::Faces(ids.to_vec())
        } else {
            let axis = (0..3)
                .max_by(|&i, &j| (high[i] - low[i]).total_cmp(&(high[j] - low[j])))
                .unwrap();
            let mid = ids.len() / 2;
            let center = |&i: &usize| faces[i].iter().map(|&j| v[j][axis]).sum::<f64>();
            ids.select_nth_unstable_by(mid, |a, b| center(a).total_cmp(&center(b)));
            let (left, right) = ids.split_at_mut(mid);
            Items::Children(Box::new([
                Self::build(v, faces, left),
                Self::build(v, faces, right),
            ]))
        };
        Self { low, high, items }
    }

    fn lower_bound(&self, p: Point) -> f64 {
        norm(std::array::from_fn(|i| {
            p[i] - p[i].clamp(self.low[i], self.high[i])
        }))
    }

    pub fn nearest(&self, m: &Mesh, p: Point, best: &mut Option<Hit>) {
        if best.is_some_and(|h| h.distance <= self.lower_bound(p)) {
            return;
        }
        match &self.items {
            Items::Children(nodes) => {
                let first = usize::from(nodes[1].lower_bound(p) < nodes[0].lower_bound(p));
                nodes[first].nearest(m, p, best);
                nodes[1 - first].nearest(m, p, best);
            }
            Items::Faces(ids) => {
                for &triangle in ids {
                    let normal = m.normals[triangle];
                    let corners = m.triangles[triangle].map(|i| m.vertices[i]);
                    let point = nearest_on_face(p, corners, normal);
                    let distance = norm(sub(point, p));
                    if distance.is_finite() && best.is_none_or(|h| distance < h.distance) {
                        *best = Some(Hit {
                            triangle,
                            normal,
                            point,
                            distance,
                        });
                    }
                }
            }
        }
    }

    pub fn cast(&self, m: &Mesh, p: Point, d: Point, visit: &mut impl FnMut(Hit, bool)) {
        // Intersect the three axis slabs with the positive half-ray.
        let (mut near, mut far) = (0_f64, f64::INFINITY);
        for i in 0..3 {
            if d[i] == 0. {
                if p[i] < self.low[i] || p[i] > self.high[i] {
                    return;
                }
            } else {
                let a = (self.low[i] - p[i]) / d[i];
                let b = (self.high[i] - p[i]) / d[i];
                near = near.max(a.min(b));
                far = far.min(a.max(b));
                if near > far * (1. + 64. * f64::EPSILON) {
                    return;
                }
            }
        }
        match &self.items {
            Items::Children(nodes) => {
                for n in nodes.iter() {
                    n.cast(m, p, d, visit);
                }
            }
            Items::Faces(ids) => {
                for &triangle in ids {
                    let normal = m.normals[triangle];
                    let den = dot(normal, d);
                    if den.abs() <= 16. * f64::EPSILON {
                        continue;
                    }
                    let corners = m.triangles[triangle].map(|i| m.vertices[i]);
                    let distance = dot(normal, sub(corners[0], p)) / den;
                    if !distance.is_finite()
                        || distance <= 64. * f64::EPSILON * norm(sub(corners[0], p))
                    {
                        continue;
                    }
                    let point = along(p, d, distance);
                    if !super::finite(point) {
                        continue;
                    }
                    let (margin, tol) = margin(point, corners, normal);
                    if margin >= -tol {
                        visit(
                            Hit {
                                triangle,
                                normal,
                                point,
                                distance,
                            },
                            margin <= tol,
                        );
                    }
                }
            }
        }
    }
}

// The minimum signed area of the three subtriangles is nonnegative
// exactly when the orthogonal projection lies on the triangle.
fn margin(p: Point, [a, b, c]: [Point; 3], n: Point) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut span = 0_f64;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let e = sub(v, u);
        min = min.min(dot(n, cross(e, sub(p, u))));
        span = span.max(dot(e, e));
    }
    (min, 64. * f64::EPSILON * span)
}

fn nearest_on_face(p: Point, corners: [Point; 3], n: Point) -> Point {
    let [a, b, c] = corners;
    if margin(p, corners, n).0 >= 0. {
        return along(p, n, dot(n, sub(a, p)));
    }
    // Outside the face the nearest point is on a segment, possibly its end.
    let mut best = (f64::INFINITY, a);
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let e = sub(v, u);
        let q = along(u, e, (dot(sub(p, u), e) / dot(e, e)).clamp(0., 1.));
        let delta = sub(q, p);
        let r2 = dot(delta, delta);
        if r2 < best.0 {
            best = (r2, q);
        }
    }
    best.1
}
