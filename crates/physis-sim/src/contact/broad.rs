//! Conservative sweep-and-prune. Select an axis by relative scene span,
//! then reject separated intervals along the other two axes. Planes have
//! infinite bounds, and must not influence the axis choice.
use super::{Body, Shape, V, unrotate};

pub(super) struct Bounds {
    pub index: usize,
    pub lo: V,
    pub hi: V,
}

impl Bounds {
    pub fn new(index: usize, b: &Body) -> Result<Self, String> {
        b.check()?;
        // The surface solver accepts intersections to 128 epsilon times
        // the larger local mesh span. The broad phase must also retain
        // these witnesses when bisection lands just outside an exact AABB.
        let tolerance = 512.
            * f64::EPSILON
            * match &b.shape {
                Shape::Mesh(m) => {
                    let (min, max) = m.bounds();
                    min.into_iter().chain(max).map(f64::abs).fold(0., f64::max)
                }
                Shape::Cuboid { half_extents } => half_extents.iter().copied().fold(0., f64::max),
                _ => 0.,
            };
        let mut lo = b.position;
        let mut hi = b.position;
        for k in 0..3 {
            match &b.shape {
                Shape::Sphere { radius } => {
                    lo[k] -= radius;
                    hi[k] += radius;
                }
                Shape::Cuboid { half_extents } => {
                    lo[k] -= half_extents[k];
                    hi[k] += half_extents[k];
                }
                Shape::Plane { .. } => {
                    return Ok(Self {
                        index,
                        lo: [f64::NEG_INFINITY; 3],
                        hi: [f64::INFINITY; 3],
                    });
                }
                Shape::Mesh(mesh) => {
                    let (min, max) = mesh.bounds();
                    let mut axis = [0.; 3];
                    axis[k] = 1.;
                    let dir = unrotate(b.orientation, axis);
                    for d in 0..3 {
                        let (x, y) = (dir[d] * min[d], dir[d] * max[d]);
                        lo[k] += x.min(y);
                        hi[k] += x.max(y);
                    }
                }
            }
            if !lo[k].is_finite() || !hi[k].is_finite() {
                return Err("non-finite body bounds".into());
            }
            // Include a rounding allowance for transformed vertices and
            // resting contacts. The narrow phase still tests true overlap.
            let pad = tolerance + 32. * f64::EPSILON * lo[k].abs().max(hi[k].abs());
            let pad = match &b.shape {
                Shape::Sphere { radius } => pad.max(1e-10 * radius),
                Shape::Cuboid { half_extents } => pad.max(1e-10 * half_extents[k]),
                _ => pad,
            };
            lo[k] -= pad;
            hi[k] += pad;
        }
        Ok(Self { index, lo, hi })
    }

    pub fn widen(&mut self, by: f64) {
        for k in 0..3 {
            self.lo[k] -= by;
            self.hi[k] += by;
        }
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        (0..3).all(|k| self.lo[k] <= other.hi[k] && other.lo[k] <= self.hi[k])
    }
}

pub(super) fn sweep(bodies: &[Body], bounds: &mut Vec<Bounds>) -> Result<usize, String> {
    bounds.clear();
    bounds.reserve(bodies.len());
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut widths = [0.; 3];
    for (i, b) in bodies.iter().enumerate() {
        let bb = Bounds::new(i, b)?;
        if !matches!(b.shape, Shape::Plane { .. }) {
            for k in 0..3 {
                lo[k] = lo[k].min(bb.lo[k]);
                hi[k] = hi[k].max(bb.hi[k]);
                widths[k] += bb.hi[k] - bb.lo[k];
            }
        }
        bounds.push(bb);
    }
    let mut axis = 0;
    let score = |k: usize| (hi[k] - lo[k]) / widths[k].max(f64::MIN_POSITIVE);
    for k in 1..3 {
        if score(k) > score(axis) {
            axis = k;
        }
    }
    bounds.sort_unstable_by(|a, b| {
        a.lo[axis]
            .total_cmp(&b.lo[axis])
            .then(a.index.cmp(&b.index))
    });
    Ok(axis)
}
