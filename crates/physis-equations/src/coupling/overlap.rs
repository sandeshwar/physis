//! Conservative heat transfer across overlapping Cartesian cells.
use super::{Evolution, HeatExchange, Program};
use crate::Grid;

/// Precomputed intersections of two uniform grids. Each axis stores a
/// one-dimensional sweep. Their Cartesian product is traversed on demand,
/// so plan storage grows with the sum of the side lengths in cells.
#[derive(Clone, Debug)]
pub struct OverlapExchange {
    law: HeatExchange,
    left: Grid,
    right: Grid,
    axes: [Vec<Span>; 3],
    masks: [Option<std::sync::Arc<[bool]>>; 2],
    count: usize,
    volume: f64,
    reduced_capacity: f64,
    rate: f64,
    cell_capacity: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
struct Span {
    left: usize,
    right: usize,
    width: f64,
}

fn matches(a: &Grid, b: &Grid) -> bool {
    a.dim == b.dim && a.shape == b.shape && a.spacing == b.spacing && a.origin == b.origin
}

fn axis(a: &Grid, b: &Grid, d: usize) -> Result<Vec<Span>, String> {
    // Translate the origin before constructing faces. For grids far from
    // zero the absolute coordinates may otherwise round to identical faces.
    let offset = b.origin[d] - a.origin[d];
    let [dx, dy] = [a.spacing[d], b.spacing[d]];
    let [n, m] = [a.shape[d], b.shape[d]];
    if offset >= n as f64 * dx || -offset >= m as f64 * dy {
        return Err("exchange domains must overlap with positive volume".into());
    }
    let mut spans = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut x, mut y) = (0., offset);
    while i < n && j < m {
        let next_x = (i + 1) as f64 * dx;
        let next_y = ((j + 1) as f64).mul_add(dy, offset);
        if !(next_x > x && next_y > y && next_x.is_finite() && next_y.is_finite()) {
            return Err("overlap faces cannot be represented at this resolution".into());
        }
        let width = next_x.min(next_y) - f64::max(x, y);
        if width > 0. {
            spans.push(Span {
                left: i,
                right: j,
                width,
            });
        }
        if next_x <= next_y {
            x = next_x;
            i += 1;
        }
        if next_y <= next_x {
            y = next_y;
            j += 1;
        }
    }
    if spans.is_empty() {
        return Err("exchange domains must overlap with positive volume".into());
    }
    Ok(spans)
}

impl HeatExchange {
    /// Build a reusable plan over the physical intersection of two boxes.
    /// Grid spacing, origin and cell counts can differ. Both grids must
    /// have the same dimension. Periodic boundaries do not tile the boxes.
    pub fn overlap(&self, left: &Program, right: &Program) -> Result<OverlapExchange, String> {
        let (a, b) = (left.grid(), right.grid());
        if a.dim != b.dim {
            return Err("exchange requires the same spatial dimension".into());
        }
        let (reduced_capacity, rate) = self.parameters()?;
        let axes = [axis(a, b, 0)?, axis(a, b, 1)?, axis(a, b, 2)?];
        let count = axes
            .iter()
            .try_fold(1usize, |n, v| n.checked_mul(v.len()))
            .filter(|&n| n <= 134_217_728)
            .ok_or("overlap exceeds 134217728 cell intersections")?;
        let widths = axes
            .each_ref()
            .map(|v| v.iter().map(|s| s.width).sum::<f64>());
        let volume = widths.iter().product::<f64>();
        // Any cell covers at most this fraction of its own volume with
        // intersected material. Rescale both rate and mixing weights so
        // tiny intersections do not need thousands of redundant sweeps.
        let covered = |grid: &Grid| {
            widths
                .iter()
                .zip(grid.spacing)
                .map(|(&w, h)| (w / h).min(1.))
                .product::<f64>()
        };
        let fraction = covered(a).max(covered(b));
        let reduced_capacity = reduced_capacity / fraction;
        let rate = rate * fraction;
        if self.conductance > 0. && rate == 0. {
            return Err("exchange rate outside numerical range".into());
        }
        let cell_capacity = [
            self.left_capacity * a.spacing.iter().product::<f64>(),
            self.right_capacity * b.spacing.iter().product::<f64>(),
        ];
        let min_vol = axes
            .iter()
            .map(|v| v.iter().map(|s| s.width).fold(f64::INFINITY, f64::min))
            .product::<f64>();
        if !volume.is_normal()
            || !cell_capacity.iter().all(|c| c.is_normal())
            || !(min_vol * reduced_capacity).is_normal()
        {
            return Err("exchange geometry or heat capacity outside numerical range".into());
        }
        let mut plan = OverlapExchange {
            masks: [left.mask.clone(), right.mask.clone()],
            law: *self,
            left: a.clone(),
            right: b.clone(),
            axes,
            count,
            volume,
            reduced_capacity,
            rate,
            cell_capacity,
        };
        if plan.masks.iter().any(Option::is_some) {
            let (mut count, mut volume, mut correction) = (0, 0., 0.);
            plan.visit(|_, _, measure| {
                count += 1;
                let delta = measure - correction;
                let sum = volume + delta;
                correction = (sum - volume) - delta;
                volume = sum;
            });
            if count == 0 {
                return Err("no overlap between active regions".into());
            }
            plan.count = count;
            plan.volume = volume;
        }
        Ok(plan)
    }
}

// Uniformization of the exchange generator A. P=I+A/rate mixes neighbours
// with nonnegative weights summing to one because each side's overlaps fit
// inside its own cell. For N ~ Poisson(rate * dt), exp(dt A) = E[P^N].
// Accumulating P^k(T)-P^(k-1)(T) with weight Pr(N>=k) keeps constants exact
// and lets both sides book exactly the same signed flux per intersection.
fn tails(z: f64) -> [f64; 128] {
    let mut p = [0.; 128];
    let mut term = (-z).exp();
    for (i, w) in p.iter_mut().enumerate() {
        term *= z / (i + 1) as f64;
        *w = term;
        if i as f64 > z && term < f64::EPSILON * 0.01 {
            break;
        }
    }
    for i in (0..127).rev() {
        p[i] += p[i + 1];
    }
    p[0] = -(-z).exp_m1();
    p
}

struct Work {
    temp: Vec<f64>,
    heat: Vec<f64>,
    capacity: f64,
}
impl Work {
    fn new(capacity: f64) -> Self {
        Self {
            temp: Vec::new(),
            heat: Vec::new(),
            capacity,
        }
    }
    fn reset(&mut self, t: &[f64]) {
        self.temp.clear();
        self.temp.extend_from_slice(t);
        self.heat.resize(t.len(), 0.);
    }
    fn update(&mut self, out: &mut [f64], weight: f64) -> Result<bool, String> {
        let mut changed = false;
        for ((t, q), value) in self.temp.iter_mut().zip(&mut self.heat).zip(out) {
            let delta = *q / self.capacity;
            *q = 0.;
            let old = *t;
            *t += delta;
            *value += weight * delta;
            if !t.is_finite() || !value.is_finite() {
                return Err("exchange exceeds numerical range".into());
            }
            changed |= old != *t;
        }
        Ok(changed)
    }
}

impl OverlapExchange {
    /// Overlap area (m²) for a 2D slice or volume (m³) for a 3D box.
    pub fn volume(&self) -> f64 {
        self.volume
    }
    /// Number of cell pairs with positive common measure.
    pub fn intersections(&self) -> usize {
        self.count
    }

    fn visit(&self, mut action: impl FnMut(usize, usize, f64)) {
        let [nx, ny, _] = self.left.shape;
        let [mx, my, _] = self.right.shape;
        for k in &self.axes[2] {
            for j in &self.axes[1] {
                let l = (k.left * ny + j.left) * nx;
                let r = (k.right * my + j.right) * mx;
                let c = k.width * j.width;
                for i in &self.axes[0] {
                    let (u, v) = (l + i.left, r + i.right);
                    if self.masks[0].as_ref().is_some_and(|m| !m[u])
                        || self.masks[1].as_ref().is_some_and(|m| !m[v])
                    {
                        continue;
                    }
                    action(u, v, c * i.width);
                }
            }
        }
    }

    fn mix(
        &self,
        x: &mut [f64],
        y: &mut [f64],
        duration: f64,
        [a, b]: &mut [Work; 2],
    ) -> Result<f64, String> {
        if self.rate == 0. {
            return Ok(0.);
        }
        let mut z = duration * self.rate;
        if !z.is_normal() {
            return Err("exchange interval outside numerical range".into());
        }
        a.reset(x);
        b.reset(y);
        let (mut total, mut correction) = (0., 0.);
        let mut sweeps = 0;
        while z > 0. {
            // For mean <=32, discarded Poisson mass above 128 is <1e-36.
            let batch = z.min(32.);
            z -= batch;
            for (index, weight) in tails(batch).into_iter().enumerate() {
                if weight == 0. {
                    break;
                }
                sweeps += 1;
                if sweeps > 16384 {
                    return Err(
                        "stiff overlap exceeded 16384 sweeps, reduce the exchange interval".into(),
                    );
                }
                self.visit(|u, v, measure| {
                    let q = (a.temp[u] - b.temp[v]) * (self.reduced_capacity * measure);
                    a.heat[u] -= q;
                    b.heat[v] += q;
                    let increment = weight * q - correction;
                    let sum = total + increment;
                    correction = (sum - total) - increment;
                    total = sum;
                });
                let moved_a = a.update(x, weight)?;
                let moved_b = b.update(y, weight)?;
                if !total.is_finite() {
                    return Err("integrated transfer exceeds numerical range".into());
                }
                if !moved_a && !moved_b {
                    if z == 0. || index == 0 {
                        return Ok(total);
                    }
                    break;
                }
            }
            a.temp.copy_from_slice(x);
            b.temp.copy_from_slice(y);
        }
        Ok(total)
    }

    /// Advance both programs to an absolute time, exchanging heat on each
    /// half interval around the independent solves. Cells are piecewise
    /// constant. Conductance scales with the intersected volume while each
    /// temperature update uses its whole cell capacity.
    ///
    /// Returns net left-to-right transfer in J/m (2D) or J (3D).
    /// On error neither solution advances.
    pub fn advance_to(
        &self,
        left: &mut Evolution<'_>,
        left_field: &str,
        right: &mut Evolution<'_>,
        right_field: &str,
        end: f64,
    ) -> Result<f64, String> {
        if !matches(&self.left, left.program.grid())
            || !matches(&self.right, right.program.grid())
            || self.masks[0] != left.program.mask
            || self.masks[1] != right.program.mask
        {
            return Err("exchange plan was built for different grids".into());
        }
        if matches(&self.left, &self.right) {
            return self
                .law
                .advance_to(left, left_field, right, right_field, end);
        }
        left.check_end(end)?;
        right.check_end(end)?;
        let start = left.solution.time;
        if start != right.solution.time {
            return Err("exchange requires synchronized clocks".into());
        }
        let (i, j) = (
            left.temperature(left_field)?,
            right.temperature(right_field)?,
        );
        let half = 0.5 * (end - start);
        let mut x = left.solution.clone();
        let mut y = right.solution.clone();
        let mut work = self.cell_capacity.map(Work::new);
        let before = self.mix(&mut x.values[i], &mut y.values[j], half, &mut work)?;
        left.evolve(&mut x, end)?;
        right.evolve(&mut y, end)?;
        let transfer = before + self.mix(&mut x.values[i], &mut y.values[j], half, &mut work)?;
        if !transfer.is_finite() {
            return Err("integrated transfer exceeds numerical range".into());
        }
        left.solution = x;
        right.solution = y;
        Ok(transfer)
    }
}
