//! Cell-centred finite volumes with one shared flux per face. A stage always
//! reads the same snapshot of every field, including in coupled source terms.

use crate::{
    AdvectionClassification, DiffusionScheme, ElasticitySpec, Grid, Integrator, Program, Scalar,
    Solution, TensorClassification, Term,
};

mod global;
mod implicit;
mod newton;
mod tetra;
pub use tetra::{TetSolution, run_tetrahedral};

#[derive(Clone, Copy)]
struct State<'a> {
    grid: &'a Grid,
    mask: Option<&'a [bool]>,
    time: f64,
    fields: &'a [Vec<f64>],
}

impl State<'_> {
    fn active(self, cell: usize) -> bool {
        self.mask.is_none_or(|m| m[cell])
    }

    /// Evaluate a scalar and, for a source term, its directional derivative
    /// with respect to one dependent field (forward-mode differentiation).
    fn eval(self, expr: &Scalar, cell: usize, wrt: Option<usize>) -> Result<(f64, f64), String> {
        use Scalar::*;
        let eval = |e: &Scalar| self.eval(e, cell, wrt);
        let (value, derivative) = match expr {
            Const(c) => (*c, 0.0),
            Time => (self.time, 0.0),
            Coord(axis) => {
                let i = cell / self.grid.shape[..*axis].iter().product::<usize>()
                    % self.grid.shape[*axis];
                (
                    self.grid.origin[*axis] + (i as f64 + 0.5) * self.grid.spacing[*axis],
                    0.0,
                )
            }
            Field(id) => {
                let field = self
                    .fields
                    .get(*id)
                    .ok_or("uninitialized field in expression")?;
                (field[cell], f64::from(wrt == Some(*id)))
            }
            Neg(x) => {
                let (a, da) = eval(x)?;
                (-a, -da)
            }
            Abs(x) => {
                let (a, da) = eval(x)?;
                (a.abs(), da * a.signum())
            }
            Sin(x) => {
                let (a, da) = eval(x)?;
                (a.sin(), da * a.cos())
            }
            Cos(x) => {
                let (a, da) = eval(x)?;
                (a.cos(), -da * a.sin())
            }
            Exp(x) => {
                let (a, da) = eval(x)?;
                let y = a.exp();
                (y, da * y)
            }
            Ln(x) => {
                let (a, da) = eval(x)?;
                (a.ln(), da / a)
            }
            Sqrt(x) => {
                let (a, da) = eval(x)?;
                let y = a.sqrt();
                (y, if da == 0.0 { 0.0 } else { 0.5 * da / y })
            }
            Pow(x, n) => {
                let (a, da) = eval(x)?;
                let y = a.powi(*n);
                let dy = match n {
                    0 => 0.0,
                    1 => da,
                    _ if da == 0.0 || a == 0.0 => 0.0,
                    _ => f64::from(*n) * (y / a) * da,
                };
                (y, dy)
            }
            Add(x, y) | Sub(x, y) | Mul(x, y) | Div(x, y) | Min(x, y) | Max(x, y) => {
                let (a, da) = eval(x)?;
                let (b, db) = eval(y)?;
                match expr {
                    Add(..) => (a + b, da + db),
                    Sub(..) => (a - b, da - db),
                    Mul(..) => (a * b, da * b + a * db),
                    Div(..) => {
                        if b == 0.0 {
                            return Err(format!(
                                "division by zero in cell {cell} at t={}",
                                self.time
                            ));
                        }
                        let quotient = a / b;
                        (quotient, (da - quotient * db) / b)
                    }
                    Min(..) if a <= b => (a, da),
                    Max(..) if a >= b => (a, da),
                    Min(..) | Max(..) => (b, db),
                    _ => unreachable!(),
                }
            }
        };
        if !value.is_finite() || !derivative.is_finite() {
            return Err(format!(
                "non-finite expression or derivative in cell {cell} at t={}",
                self.time
            ));
        }
        Ok((value, derivative))
    }

    /// The size of the terms an expression is made of. Rounding leaves an
    /// error of about `EPSILON` times this in its value, whatever the units,
    /// so it is the scale to judge a residual by.
    fn magnitude(self, expr: &Scalar, cell: usize) -> Result<f64, String> {
        use Scalar::*;
        let size = |e: &Scalar| self.magnitude(e, cell);
        let value = |e: &Scalar| self.eval(e, cell, None).map(|(v, _)| v);
        Ok(match expr {
            Const(_) | Time | Coord(_) | Field(_) => value(expr)?.abs(),
            Neg(x) | Abs(x) => size(x)?,
            Add(x, y) | Sub(x, y) => size(x)? + size(y)?,
            Mul(x, y) => size(x)? * size(y)?,
            Min(x, y) | Max(x, y) => size(x)?.max(size(y)?),
            Div(x, y) => {
                let divisor = value(y)?.abs();
                size(x)? / divisor * (size(y)? / divisor)
            }
            Pow(x, n) if *n >= 0 => size(x)?.powi(*n),
            Pow(x, n) => {
                let base = value(x)?.abs();
                base.powi(*n) * (size(x)? / base)
            }
            Sin(x) | Cos(x) => value(expr)?.abs() + f64::EPSILON * size(x)?,
            Exp(x) => value(expr)? * (1.0 + size(x)?),
            Ln(x) => value(expr)?.abs() + size(x)? / value(x)?.abs(),
            Sqrt(x) => size(x)?.sqrt(),
        })
    }

    fn value(self, expr: &Scalar, cell: usize) -> Result<f64, String> {
        if !self.active(cell) {
            return Ok(0.);
        }
        self.eval(expr, cell, None).map(|(v, _)| v)
    }
}

/// Evaluate an expression in every active cell. Inactive cells read zero.
pub(super) fn sample(
    program: &Program,
    expr: &Scalar,
    values: &[Vec<f64>],
    time: f64,
) -> Result<Vec<f64>, String> {
    let state = State {
        grid: &program.grid,
        mask: program.active_mask(),
        time,
        fields: values,
    };
    (0..program.grid.shape.iter().product())
        .map(|cell| state.value(expr, cell))
        .collect()
}

/// Rasterize the static region before allocating time-stepping buffers.
pub(super) fn sample_region(grid: &Grid, expr: &Scalar) -> Result<Vec<bool>, String> {
    if dependencies(expr, &mut Vec::new()) {
        return Err("region must be independent of time".into());
    }
    let state = State {
        grid,
        mask: None,
        fields: &[],
        time: 0.,
    };
    (0..grid.shape.iter().product())
        .map(|i| state.value(expr, i).map(|x| x > 0.))
        .collect()
}

/// Return the set of dependencies and whether the expression reads time.
fn dependencies(expr: &Scalar, ids: &mut Vec<usize>) -> bool {
    use Scalar::*;
    match expr {
        Field(i) => {
            if !ids.contains(i) {
                ids.push(*i);
            }
            false
        }
        Time => true,
        Const(_) | Coord(_) => false,
        Neg(x) | Abs(x) | Sin(x) | Cos(x) | Exp(x) | Ln(x) | Sqrt(x) | Pow(x, _) => {
            dependencies(x, ids)
        }
        Add(x, y) | Sub(x, y) | Mul(x, y) | Div(x, y) | Min(x, y) | Max(x, y) => {
            // Visit both operands even when the first is time dependent.
            dependencies(x, ids) | dependencies(y, ids)
        }
    }
}

/// A sparse comparison matrix. The row for each evolved field contains
/// maximum source sensitivities and finite-volume outflow rates. A field
/// referenced more than once may contribute several entries to one row.
#[derive(Default)]
struct Rates {
    sources: Vec<(usize, f64)>,
    // Per term, the transported field first, then each evolved field used
    // in its multiplier, conductivity or velocity.
    transport: Vec<Vec<(usize, f64)>>,
}

impl Rates {
    fn new(program: &Program) -> (Vec<Self>, bool) {
        let mut rows = (0..program.fields.len())
            .map(|_| Self::default())
            .collect::<Vec<_>>();
        let mut time_resolution = false;
        for eq in &program.equations {
            let row = &mut rows[eq.field];
            let mut ids = Vec::new();
            time_resolution |= dependencies(&eq.source, &mut ids);
            for id in ids {
                if program.evolved().any(|i| i == id) {
                    row.sources.push((id, 0.0));
                    time_resolution = true;
                }
            }
            for term in &eq.terms {
                let mut fields = Vec::new();
                let mut reads_time = |e| dependencies(e, &mut fields);
                let field = match term {
                    Term::Diffusion {
                        scale,
                        coefficient,
                        field,
                    } => {
                        time_resolution |= reads_time(scale) | reads_time(coefficient);
                        *field
                    }
                    Term::Advection {
                        scale,
                        velocity,
                        field,
                        ..
                    } => {
                        time_resolution |= reads_time(scale);
                        for v in velocity {
                            time_resolution |= reads_time(v);
                        }
                        *field
                    }
                };
                let mut entries = vec![(field, 0.0)];
                for id in fields {
                    if program.evolved().any(|i| i == id) {
                        entries.push((id, 0.0));
                    }
                }
                row.transport.push(entries);
            }
        }
        (rows, time_resolution)
    }

    /// Each weighted infinity norm bounds the spectral radius. Improve the
    /// bound with a few damped power iterations. This avoids letting a large
    /// conversion factor between two fields of unlike units dictate the step.
    /// Prescribed fields have zero rows and no time step restriction.
    fn bound(rows: &[Self], weights: &mut [f64], next: &mut [f64]) -> Result<f64, String> {
        weights.fill(1.0);
        let mut bound = f64::INFINITY;
        for _ in 0..12 {
            let mut upper = 0.0_f64;
            let mut norm = 0.0_f64;
            let mut lower = f64::INFINITY;
            let mut underflowed = false;
            for (i, row) in rows.iter().enumerate() {
                let sum = row
                    .sources
                    .iter()
                    .chain(row.transport.iter().flatten())
                    .map(|&(j, rate)| rate * weights[j])
                    .sum::<f64>();
                if !sum.is_finite() {
                    return Err("non-finite stability rate".to_owned());
                }
                if weights[i] == 0.0 && sum > 0.0 {
                    underflowed = true;
                    break;
                }
                if weights[i] > 0.0 {
                    let rate = sum / weights[i];
                    lower = lower.min(rate);
                    upper = upper.max(rate);
                }
                next[i] = weights[i].sqrt() * sum.sqrt();
                norm = norm.max(next[i]);
            }
            if underflowed {
                break;
            }
            bound = bound.min(upper);
            if norm == 0.0 || upper <= lower * (1.0 + 1e-9) {
                break;
            }
            for (w, &x) in weights.iter_mut().zip(next.iter()) {
                *w = x / norm;
            }
        }
        Ok(bound)
    }
}

/// Reuse the CPU comparison-matrix bound on packed evolving components.
/// Prescribed fields have zero rows and no feedback in this subset.
pub(super) fn uniform_bound(
    components: &[crate::UniformComponent],
    flux_rates: &[f64],
) -> Result<f64, String> {
    let rows = components
        .iter()
        .enumerate()
        .map(|(i, c)| Rates {
            sources: c.reactions.iter().map(|&(j, a)| (j, a.abs())).collect(),
            transport: vec![vec![(i, flux_rates[i])]],
        })
        .collect::<Vec<_>>();
    Rates::bound(&rows, &mut vec![0.; rows.len()], &mut vec![0.; rows.len()])
}

// Scale the harmonic face mean by the smaller coefficient. Its sensitivity
// follows from dH/dp = 2 (q/(p+q))², with both inputs nonnegative.
fn harmonic(p: f64, q: f64) -> f64 {
    if p == 0.0 || q == 0.0 {
        return 0.0;
    }
    p.min(q) * (2.0 / (1.0 + p.min(q) / p.max(q)))
}

fn harmonic_sensitivity(p: f64, q: f64, dp: f64, dq: f64) -> f64 {
    let scale = p.max(q);
    if scale == 0.0 {
        return 2.0 * (dp + dq);
    }
    let (a, b) = (p / scale, q / scale);
    2.0 * ((b / (a + b)).powi(2) * dp + (a / (a + b)).powi(2) * dq)
}

/// The difference of adjacent corrected jumps gives the five-point
/// fourth-order second derivative along an axis. Extend by reflection at
/// closed walls (zero exterior jump), or wrap within the same grid line.
fn limited_jump(
    u: &[f64],
    l: usize,
    r: usize,
    stride: usize,
    width: usize,
    periodic: bool,
    mask: Option<&[bool]>,
) -> f64 {
    let before = if l % width >= stride {
        l - stride
    } else if periodic {
        l + width - stride
    } else {
        l
    };
    let after = if r % width < width - stride {
        r + stride
    } else if periodic {
        r + stride - width
    } else {
        r
    };
    // The same reflection closes an interior wall without reaching through
    // the excluded neighbour for the fourth-order correction.
    let before = if mask.is_some_and(|m| !m[before]) {
        l
    } else {
        before
    };
    let after = if mask.is_some_and(|m| !m[after]) {
        r
    } else {
        after
    };
    let jump = u[r] - u[l];
    let corrected = jump + ((jump - (u[l] - u[before])) + (jump - (u[after] - u[r]))) / 12.0;
    // Keep a nonnegative effective face diffusivity, bounded by 4/3 of
    // the physical value. A zero jump must carry no flux.
    let bound = (4.0 / 3.0) * jump;
    corrected.clamp(bound.min(0.0), bound.max(0.0))
}

struct Faces {
    scale: Vec<f64>,
    coefficient: Vec<f64>,
    rate: Vec<f64>,
}

impl Faces {
    fn new(n: usize) -> Self {
        Self {
            scale: vec![0.0; n],
            coefficient: vec![0.0; n],
            rate: vec![0.0; n],
        }
    }

    fn accumulate(
        &mut self,
        term: &Term,
        output: usize,
        state: State<'_>,
        rhs: &mut [f64],
        wrt: Option<usize>,
        scheme: DiffusionScheme,
    ) -> Result<f64, String> {
        let grid = state.grid;
        let (scale, field) = match term {
            Term::Diffusion { scale, field, .. } | Term::Advection { scale, field, .. } => {
                (scale, *field)
            }
        };
        let u = &state.fields[field];
        let limited = scheme == DiffusionScheme::LimitedFourthOrder
            && field == output
            && matches!(
                term,
                Term::Diffusion {
                    scale: Scalar::Const(_),
                    coefficient: Scalar::Const(_),
                    ..
                }
            );
        self.rate.fill(0.0);
        let populate = |values: &mut [f64], expr: &Scalar| -> Result<(), String> {
            if let Scalar::Const(x) = expr
                && x.is_finite()
            {
                values.fill(*x);
            } else {
                for (i, value) in values.iter_mut().enumerate() {
                    *value = state.value(expr, i)?;
                }
            }
            Ok(())
        };
        populate(&mut self.scale, scale)?;
        if let Term::Diffusion { coefficient, .. } = term {
            populate(&mut self.coefficient, coefficient)?;
            if let Some(i) = self
                .coefficient
                .iter()
                .zip(&self.scale)
                .position(|(&k, &s)| k < 0. || (field == output && s < 0.))
            {
                return Err(format!(
                    "negative diffusion in cell {i} at t={}",
                    state.time
                ));
            }
        }
        let mut stride = 1;
        for axis in 0..grid.dim {
            let h = grid.spacing[axis];
            let extent = grid.shape[axis];
            let width = stride * extent;
            if let Term::Advection { velocity, .. } = term {
                populate(&mut self.coefficient, &velocity[axis])?;
            }
            // Exterior faces have zero through-flux. For periodic axes,
            // connect the last cell to the first exactly once instead.
            for l in 0..u.len() {
                let r = if l % width < width - stride {
                    l + stride
                } else if grid.periodic && extent > 1 {
                    l + stride - width
                } else {
                    continue;
                };
                if !state.active(l) || !state.active(r) {
                    continue;
                }
                let (a, b) = (self.scale[l], self.scale[r]);
                let (p, q) = (self.coefficient[l], self.coefficient[r]);
                // A changing coefficient can feed back on the evolved field
                // even if the transported field is prescribed. Accumulate an
                // absolute derivative bound on each side of the face. These
                // extra sweeps only run for state-dependent coefficients.
                if wrt.is_some() {
                    let slope = |expr, i| state.eval(expr, i, wrt).map(|(_, d)| d.abs());
                    let (da, db) = (slope(scale, l)?, slope(scale, r)?);
                    let jump = (u[r] - u[l]).abs();
                    let (dl, dr) = match term {
                        Term::Diffusion { coefficient, .. } => {
                            let k = harmonic(p, q);
                            let dk = harmonic_sensitivity(
                                p,
                                q,
                                slope(coefficient, l)?,
                                slope(coefficient, r)?,
                            );
                            (
                                (da * k + a.abs() * dk) * jump / h / h,
                                (db * k + b.abs() * dk) * jump / h / h,
                            )
                        }
                        Term::Advection {
                            velocity,
                            conservative,
                            ..
                        } => {
                            let (dp, dq) = (slope(&velocity[axis], l)?, slope(&velocity[axis], r)?);
                            if *conservative {
                                let v = (0.5 * p + 0.5 * q).abs();
                                let dv = 0.5 * dp + 0.5 * dq;
                                let magnitude = u[l].abs().max(u[r].abs());
                                (
                                    (da * v + a.abs() * dv) * magnitude / h,
                                    (db * v + b.abs() * dv) * magnitude / h,
                                )
                            } else {
                                let dl = if a * p <= 0.0 {
                                    (da * p.abs() + a.abs() * dp) * jump / h
                                } else {
                                    0.0
                                };
                                let dr = if b * q >= 0.0 {
                                    (db * q.abs() + b.abs() * dq) * jump / h
                                } else {
                                    0.0
                                };
                                (dl, dr)
                            }
                        }
                    };
                    self.rate[l] += dl;
                    self.rate[r] += dr;
                    continue;
                }
                let (left, right, rate_l, rate_r) = match term {
                    Term::Diffusion { .. } => {
                        let rate = harmonic(p, q) / h / h;
                        let (jump, max_rate) = if limited {
                            // Account for the largest allowed face coefficient
                            // even if the current jump is small or zero.
                            (
                                limited_jump(u, l, r, stride, width, grid.periodic, state.mask),
                                rate * (4.0 / 3.0),
                            )
                        } else {
                            (u[r] - u[l], rate)
                        };
                        let flux = rate * jump;
                        (a * flux, -b * flux, a.abs() * max_rate, b.abs() * max_rate)
                    }
                    Term::Advection {
                        conservative: true, ..
                    } => {
                        if (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0) {
                            return Err("conservative advection scale changes sign across a face"
                                .to_owned());
                        }
                        let v = (0.5 * p + 0.5 * q) / h;
                        let upstream = if (v >= 0.0) == (a >= 0.0 && b >= 0.0) {
                            l
                        } else {
                            r
                        };
                        let flux = v * u[upstream];
                        (-a * flux, b * flux, (a * v).max(0.0), (-b * v).max(0.0))
                    }
                    Term::Advection {
                        conservative: false,
                        ..
                    } => {
                        // v dot grad(u) samples velocity locally, preserving a
                        // uniform state even when the velocity has divergence.
                        let from_r = (-a * p / h).max(0.0);
                        let from_l = (b * q / h).max(0.0);
                        let jump = u[r] - u[l];
                        (from_r * jump, -from_l * jump, from_r, from_l)
                    }
                };
                rhs[l] += left;
                rhs[r] += right;
                self.rate[l] += rate_l;
                self.rate[r] += rate_r;
            }
            stride = width;
        }
        self.rate.iter().try_fold(0.0_f64, |max, &rate| {
            if rate.is_finite() {
                Ok(max.max(rate))
            } else {
                Err("non-finite transport rate".to_owned())
            }
        })
    }
}

impl Integrator {
    fn implicit_sources(self) -> bool {
        matches!(self, Self::Newton | Self::GlobalNewton)
    }

    fn implicit_term(self, term: &Term, field: usize) -> bool {
        match self {
            Self::Newton | Self::Imex => implicit::self_diffusion(term, field),
            Self::GlobalNewton => matches!(term, Term::Diffusion { .. }),
            Self::Explicit | Self::Auto => false,
        }
    }
}

/// Whether evolving fields feed back on each other through terms the method
/// treats explicitly. Only then can a mode oscillate without damping, which
/// two stages amplify at any step size.
pub(super) fn has_feedback(program: &Program, integrator: Integrator) -> bool {
    // An algebraic field can carry the feedback out of sight of the equations.
    if !program.dae_pointwise.is_empty() || program.dae_spatial.is_some() {
        return true;
    }
    let mut reads = vec![Vec::new(); program.fields.len()];
    for eq in &program.equations {
        let row = &mut reads[eq.field];
        if !integrator.implicit_sources() {
            dependencies(&eq.source, row);
        }
        for term in &eq.terms {
            if integrator.implicit_term(term, eq.field) {
                continue;
            }
            let (Term::Diffusion { scale, field, .. } | Term::Advection { scale, field, .. }) =
                term;
            row.push(*field);
            dependencies(scale, row);
            match term {
                Term::Diffusion { coefficient, .. } => {
                    dependencies(coefficient, row);
                }
                Term::Advection { velocity, .. } => {
                    for v in velocity {
                        dependencies(v, row);
                    }
                }
            }
        }
    }
    has_cycle(&reads)
}

/// Whether following the reads from some field leads back to it through at
/// least one other field.
pub(super) fn has_cycle(reads: &[Vec<usize>]) -> bool {
    (0..reads.len()).any(|start| {
        let mut seen = vec![false; reads.len()];
        let mut open = vec![start];
        while let Some(at) = open.pop() {
            for &next in reads[at].iter().filter(|&&next| next != at) {
                if next == start {
                    return true;
                }
                if !std::mem::replace(&mut seen[next], true) {
                    open.push(next);
                }
            }
        }
        false
    })
}

struct Operator {
    integrator: Integrator,
    rows: Vec<Rates>,
    faces: Faces,
    weights: Vec<f64>,
    next: Vec<f64>,
}

impl Operator {
    fn stage(
        &mut self,
        p: &Program,
        values: &[Vec<f64>],
        time: f64,
        slopes: &mut [Vec<f64>],
    ) -> Result<f64, String> {
        if slopes.is_empty() {
            return Ok(0.0);
        }
        let state = State {
            grid: &p.grid,
            mask: p.active_mask(),
            time,
            fields: values,
        };
        for (eq, rhs) in p.equations.iter().zip(slopes) {
            let name = &p.fields[eq.field].name;
            let row = &mut self.rows[eq.field];
            for (_, rate) in &mut row.sources {
                *rate = 0.0;
            }
            if self.integrator.implicit_sources() {
                rhs.fill(0.);
            } else if let Scalar::Const(x) = eq.source {
                rhs.fill(x);
                if x != 0.
                    && let Some(mask) = state.mask
                {
                    for (value, &active) in rhs.iter_mut().zip(mask) {
                        if !active {
                            *value = 0.;
                        }
                    }
                }
            } else {
                for (i, value) in rhs.iter_mut().enumerate() {
                    if !state.active(i) {
                        *value = 0.;
                    } else if row.sources.is_empty() {
                        *value = state
                            .value(&eq.source, i)
                            .map_err(|e| format!("{name}: {e}"))?;
                    } else {
                        for (j, rate) in &mut row.sources {
                            let (v, dv) = state
                                .eval(&eq.source, i, Some(*j))
                                .map_err(|e| format!("{name}: {e}"))?;
                            *value = v;
                            *rate = rate.max(dv.abs());
                        }
                    }
                }
            }
            for (term, rates) in eq.terms.iter().zip(&mut row.transport) {
                if self.integrator.implicit_term(term, eq.field) {
                    continue;
                }
                for (i, (id, rate)) in rates.iter_mut().enumerate() {
                    let wrt = (i > 0).then_some(*id);
                    *rate = self
                        .faces
                        .accumulate(term, eq.field, state, rhs, wrt, p.diffusion_scheme)
                        .map_err(|e| format!("{name}: {e}"))?;
                }
            }
            if let Some(i) = rhs.iter().position(|v| !v.is_finite()) {
                return Err(format!("{name}: non-finite rate in cell {i} at t={time}"));
            }
        }
        Rates::bound(&self.rows, &mut self.weights, &mut self.next)
    }
}

pub(super) fn initialize(
    program: &Program,
    time: f64,
    imported: Option<Vec<Vec<f64>>>,
) -> Result<Solution, String> {
    let cells = program
        .grid
        .shape
        .iter()
        .try_fold(1usize, |n, &m| n.checked_mul(m))
        .ok_or("grid cell count overflows")?;
    if !time.is_finite() || !(0.0..=program.duration).contains(&time) {
        return Err("initial time must be inside the program's duration".into());
    }
    let volume = program.grid.spacing.iter().product::<f64>();
    if !volume.is_finite() || volume <= 0.0 {
        return Err("invalid cell volume".to_owned());
    }
    let values = if let Some(mut data) = imported {
        if data.len() != program.fields.len() || data.iter().any(|v| v.len() != cells) {
            return Err("imported state must provide one complete cell array per field".into());
        }
        if let Some(mask) = program.active_mask() {
            for field in &mut data {
                for (v, &active) in field.iter_mut().zip(mask) {
                    if !active {
                        *v = 0.;
                    }
                }
            }
        }
        data
    } else {
        let mut values = Vec::with_capacity(program.fields.len());
        for field in &program.fields {
            let state = State {
                grid: &program.grid,
                mask: program.active_mask(),
                time,
                fields: &values,
            };
            let mut data = Vec::with_capacity(cells);
            for i in 0..cells {
                data.push(
                    state
                        .value(&field.initial, i)
                        .map_err(|e| format!("initial {}: {e}", field.name))?,
                );
            }
            values.push(data);
        }
        values
    };
    let mut initial_integrals = Vec::with_capacity(values.len());
    for (field, data) in program.fields.iter().zip(&values) {
        let mut integral = 0.0;
        let mut correction = 0.0;
        for &value in data {
            let delta = value * volume - correction;
            let sum = integral + delta;
            correction = (sum - integral) - delta;
            integral = sum;
        }
        if !integral.is_finite() {
            return Err(format!("non-finite initial integral for {}", field.name));
        }
        initial_integrals.push(integral);
    }
    Ok(Solution {
        integrator: implicit::select(program, &values, time)?,
        values,
        initial_integrals,
        time,
        steps: 0,
        max_courant: 0.0,
    })
}

pub(super) fn checked_step(dt: f64, rate: f64, limit: f64, fixed: bool) -> Result<f64, String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err("timestep must be positive and finite".to_owned());
    }
    if rate * dt <= limit * (1.0 + 8.0 * f64::EPSILON) {
        Ok(dt)
    } else if fixed {
        Err(format!(
            "fixed timestep {dt:e} exceeds the CFL limit of {:e} seconds",
            limit / rate
        ))
    } else {
        Ok(limit / rate)
    }
}

/// Advance the coupled program with its selected method. The observer receives all
/// fields in declaration order after each accepted step. A step cap stops early
/// and never extends the timestep. A zero cap returns just the initial state.
///
/// # Errors
///
/// Rejects invalid arithmetic, stalled time, negative diffusivity and fixed
/// steps exceeding the stability estimate. Observer failures are propagated.
pub fn run<F>(program: &Program, cap: Option<u32>, observe: F) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    run_core(program, None, 0., cap.map(|cap| cap as usize), observe)
}

/// Advance the coupled program from replacement initial field values.
///
/// `initial` maps a declared field name to a complete x-fastest cell array
/// replacing that field's declared initial expression; fields not named
/// keep their declared initial values. The clock starts at 0, exactly as
/// in [`run`], so use [`run_with_initial_at`] to continue a checkpoint at
/// its absolute time (where the final clipped step and any time-dependent
/// terms align with an uninterrupted run). `steps_to_run` is a step cap in
/// the sense of [`run`]: `Some(n)` takes at most `n` steps and never steps
/// past the program duration, `Some(0)` returns just the (replaced) initial
/// state, and `None` runs to the program duration. Counts above `u32::MAX`
/// saturate to that cap. The returned `steps`/`time` count this leg only.
///
/// # Errors
///
/// Rejects an unknown or duplicate field name, a replacement array whose
/// length differs from the grid cell count, or a non-finite replacement
/// value, plus every failure of [`run`].
pub fn run_with_initial<F>(
    program: &Program,
    initial: &[(String, Vec<f64>)],
    steps_to_run: Option<usize>,
    observe: F,
) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    run_with_initial_at(program, initial, 0., steps_to_run, observe)
}

/// Advance the coupled program from replacement initial field values at an
/// absolute start time in seconds. This is [`run_with_initial`] with the
/// clock seeded at `start_time`, for checkpoint continuation: stepping
/// then follows the same dt sequence (including a final step clipped to
/// the remaining duration) and evaluates time-dependent terms at the same
/// absolute times as the uninterrupted run that produced the checkpoint.
/// `start_time` must lie within the program duration, as in initialization.
///
/// # Errors
///
/// As [`run_with_initial`], and rejects a start time outside the duration.
pub fn run_with_initial_at<F>(
    program: &Program,
    initial: &[(String, Vec<f64>)],
    start_time: f64,
    steps_to_run: Option<usize>,
    observe: F,
) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    run_core(program, Some(initial), start_time, steps_to_run, observe)
}

/// Advance from replacement initial field values at an absolute start
/// time with the compensated-clock state seeded to `clock_error` and
/// the end-snap threshold seeded to `snap`, returning the leg's
/// solution together with its final compensated-clock error.
///
/// This is the chunked-driving counterpart of
/// [`run_with_initial_at`]: a driver that advances a program one
/// internal step per call (for example a session loop with
/// commit/rollback semantics) seeds each leg with the clock replica
/// carried across legs, so internal step sizes and stage times match
/// an uninterrupted run bit-for-bit, including for time-dependent
/// terms. Passing `clock_error = 0.0` and
/// `snap = 8 * f64::EPSILON * (duration - start_time)` reproduces
/// [`run_with_initial_at`] exactly. For elasticity-dispatch and
/// DG-classified advection programs the returned clock error is
/// `0.0` (those dispatches advance a plain elapsed sum); seeded
/// chunk drivers step elasticity programs through
/// [`crate::tensor::Elasticity2d`] directly instead, and DG
/// programs reject overrides so the session probe keeps them on
/// the direct path (see [`AdvectionClassification`]).
///
/// # Errors
///
/// As [`run_with_initial_at`].
pub fn run_with_initial_at_seeded<F>(
    program: &Program,
    initial: &[(String, Vec<f64>)],
    start_time: f64,
    clock_error: f64,
    snap: f64,
    steps_to_run: Option<usize>,
    observe: F,
) -> Result<(Solution, f64), String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    run_core_seeded(
        program,
        Some(initial),
        start_time,
        steps_to_run,
        observe,
        clock_error,
        snap,
    )
}

/// Resolved dispatch parameters for an isotropic,
/// thermoelasticity, or anisotropic elasticity program (see
/// [`TensorClassification`]): the
/// [`crate::tensor::Elasticity2d`] material parameters, the field
/// indices of the displacement, velocity, stress and (for
/// thermoelasticity) temperature entries in `Program::fields` order,
/// and the resolved mechanical step size. Chunked drivers that
/// advance such programs one step at a time from carried state use
/// this to seed `Elasticity2d` from the state instead of re-running
/// the declared initial displacement: the state carries
/// displacement/velocity/stress (and the frozen temperature) across
/// legs, exactly as the direct dispatch rebuilds them per step.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticityDispatch {
    pub lambda: f64,
    pub mu: f64,
    pub rho: f64,
    /// Linear thermal expansion coefficient (0 for plain isotropic).
    pub alpha: f64,
    /// Stress-free reference temperature.
    pub t_ref: f64,
    /// Index of the flattened `[ux, uy]` displacement field.
    pub displacement: usize,
    /// Index of the flattened `[sxx, syy, sxy]` stress field.
    pub stress: usize,
    /// Index of the flattened `[vx, vy]` velocity field, if declared.
    pub velocity: Option<usize>,
    /// Index of the frozen scalar temperature field, if thermoelastic.
    pub temperature: Option<usize>,
    /// Anisotropic Voigt stiffness matrix, when the program
    /// classifies as `AnisotropicElasticity2d` (`lambda`/`mu` then
    /// hold its `C12`/`C66` isotropic part); `None` otherwise.
    /// Chunked drivers seed `Elasticity2d` with it exactly as
    /// `run_elasticity` does.
    pub stiffness: Option<[[f64; 3]; 3]>,
    /// Mechanical step size: the program's `max_dt` when set and
    /// positive-finite, else half the library stable step (mirroring
    /// the direct dispatch in `run_elasticity`).
    pub dt: f64,
}

/// The wave-speed limit of [`crate::tensor::Elasticity2d::stable_dt`],
/// evaluated without allocating a simulator.
fn elastic_stable_dt(program: &Program, spec: &ElasticitySpec) -> f64 {
    let modulus = match spec.stiffness {
        Some(c) => c[0][0].max(c[1][1]).max(c[2][2]),
        None => spec.lambda + 2.0 * spec.mu,
    };
    0.5 * program.grid.spacing[0].min(program.grid.spacing[1]) / (modulus / spec.rho).sqrt()
}

/// The step an elasticity program integrates with. `max_dt` only lowers the
/// `max_courant` step; a `fixed` step above the stability limit is an error.
pub(crate) fn elastic_step(program: &Program) -> Result<f64, String> {
    let spec = program
        .elasticity
        .as_ref()
        .ok_or("not an elasticity program")?;
    let stable = elastic_stable_dt(program, spec);
    if !(stable.is_finite() && stable > 0.0) {
        return Err("the elastic wave speed gives no positive stable timestep".into());
    }
    if program.fixed_dt {
        let dt = program.max_dt.ok_or("fixed timestep without a value")?;
        if dt > stable * (1.0 + 1e-9) {
            return Err(format!(
                "fixed timestep {dt} s exceeds the elastic stability limit {stable} s on this grid; lower it or use local_cfl"
            ));
        }
        return Ok(dt);
    }
    let dt = program.courant * stable;
    Ok(program.max_dt.map_or(dt, |cap| cap.min(dt)))
}

/// The [`ElasticityDispatch`] for `program`, when it classifies as
/// isotropic, thermoelasticity, or anisotropic elasticity and would
/// dispatch to [`crate::tensor::Elasticity2d`] in [`run`]; `None`
/// otherwise.
pub fn elasticity_dispatch(program: &Program) -> Option<ElasticityDispatch> {
    let spec = program.elasticity.as_ref()?;
    // `compile` already rejected a program with no acceptable step.
    let dt = elastic_step(program).ok()?;
    Some(ElasticityDispatch {
        lambda: spec.lambda,
        mu: spec.mu,
        rho: spec.rho,
        alpha: spec.alpha,
        t_ref: spec.t_ref,
        displacement: spec.displacement,
        stress: spec.stress,
        velocity: spec.velocity,
        temperature: spec.temperature,
        stiffness: spec.stiffness,
        dt,
    })
}

fn pointwise_state<'a>(program: &'a Program, values: &'a [Vec<f64>], time: f64) -> State<'a> {
    State {
        grid: &program.grid,
        mask: program.active_mask(),
        time,
        fields: values,
    }
}

/// Relative accuracy of the algebraic solves.
const ALGEBRAIC_TOL: f64 = 1e-12;

/// Solve the pointwise algebraic constraints `g = 0` independently in
/// every active cell by coupled Newton iteration over the algebraic
/// fields (one residual per field), with the exact Jacobian, dense
/// Gaussian elimination and at most 100 iterations. The initial guess in
/// each cell is the algebraic values already present in `values` (the
/// previous stage or accepted state). No-op for programs without
/// pointwise laws.
///
/// Each residual is judged against the size of its own terms, so the
/// result has the same relative accuracy in any unit. A root where the
/// terms vanish together, such as `z * z == 0`, has no such scale: when
/// the iterations run out it is accepted against the terms at the guess.
fn solve_pointwise_algebraic(
    program: &Program,
    values: &mut [Vec<f64>],
    time: f64,
) -> Result<(), String> {
    if program.dae_residuals.is_empty() {
        return Ok(());
    }
    let indices = &program.dae_pointwise_indices;
    let names = &program.dae_pointwise;
    let residuals = &program.dae_residuals;
    if indices.len() != names.len() || residuals.len() != names.len() {
        return Err("pointwise algebraic program metadata is inconsistent".into());
    }
    let evaluate = |values: &[Vec<f64>], cell: usize, wrt: Option<usize>| {
        let state = pointwise_state(program, values, time);
        residuals
            .iter()
            .map(|g| state.eval(g, cell, wrt))
            .collect::<Result<Vec<_>, _>>()
    };
    let within = |values: &[Vec<f64>], cell: usize, scale: Option<&[f64]>| {
        let state = pointwise_state(program, values, time);
        for (i, g) in residuals.iter().enumerate() {
            let size = match scale {
                Some(scale) => scale[i],
                None => state.magnitude(g, cell)?,
            };
            if state.eval(g, cell, None)?.0.abs() > ALGEBRAIC_TOL * size {
                return Ok(false);
            }
        }
        Ok::<_, String>(true)
    };
    let cells = values[indices[0]].len();
    for cell in 0..cells {
        if !program.active_mask().is_none_or(|mask| mask[cell]) {
            continue;
        }
        let mut at_guess: Option<Vec<f64>> = None;
        let mut converged = false;
        for _ in 0..100 {
            if within(values, cell, None)? {
                converged = true;
                break;
            }
            if at_guess.is_none() {
                let state = pointwise_state(program, values, time);
                at_guess = Some(
                    residuals
                        .iter()
                        .map(|g| state.magnitude(g, cell))
                        .collect::<Result<_, _>>()?,
                );
            }
            let gz = evaluate(values, cell, None)?;
            let rhs: Vec<f64> = gz.iter().map(|(g, _)| -g).collect();
            let solve = |columns: Vec<Vec<f64>>| {
                let jacobian: Vec<Vec<f64>> = (0..residuals.len())
                    .map(|i| columns.iter().map(|column| column[i]).collect())
                    .collect();
                solve_pointwise_linear(&jacobian, &rhs)
            };
            let exact = indices
                .iter()
                .map(|&j| {
                    let column = evaluate(values, cell, Some(j))?;
                    Ok(column.into_iter().map(|(_, dg)| dg).collect())
                })
                .collect::<Result<Vec<Vec<f64>>, String>>();
            let delta = match exact.and_then(&solve) {
                Ok(delta) => delta,
                // A stationary point, such as `z * z == y` at `z = 0`: a
                // finite difference still has a slope to leave it by.
                Err(_) => {
                    let mut columns = Vec::with_capacity(indices.len());
                    for &j in indices {
                        let kept = values[j][cell];
                        let h = f64::EPSILON.sqrt() * kept.abs().max(1.0);
                        values[j][cell] = kept + h;
                        let moved = evaluate(values, cell, None);
                        values[j][cell] = kept;
                        columns.push(
                            moved?
                                .iter()
                                .zip(&gz)
                                .map(|((a, _), (b, _))| (a - b) / h)
                                .collect(),
                        );
                    }
                    solve(columns).map_err(|e| {
                        format!(
                            "pointwise algebraic Newton for {} in cell {cell} at t={time}: {e}",
                            names.join(", ")
                        )
                    })?
                }
            };
            for (&j, step) in indices.iter().zip(&delta) {
                values[j][cell] += step;
                if !values[j][cell].is_finite() {
                    return Err(format!(
                        "pointwise algebraic Newton for {} produced a non-finite iterate in cell {cell} at t={time}",
                        names.join(", ")
                    ));
                }
            }
        }
        if !converged && !within(values, cell, at_guess.as_deref())? {
            return Err(format!(
                "pointwise algebraic Newton for {} did not converge in 100 iterations in cell {cell} at t={time}",
                names.join(", ")
            ));
        }
    }
    Ok(())
}

/// Discrete cell Laplacian L_h (div(grad)) with the runtime diffusion
/// stencil: interior faces couple neighbouring active cells, periodic
/// axes wrap, and no-flux or masked-inactive faces contribute nothing
/// (mirrored ghost cell), exactly as the face-flux accumulation does.
fn apply_laplacian(grid: &Grid, mask: Option<&[bool]>, x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    let mut stride = 1usize;
    for axis in 0..grid.dim {
        let extent = grid.shape[axis];
        let width = stride * extent;
        let inv_h2 = 1.0 / (grid.spacing[axis] * grid.spacing[axis]);
        for cell in 0..x.len() {
            if mask.is_some_and(|m| !m[cell]) {
                continue;
            }
            let along = (cell % width) / stride;
            let plus = if along + 1 < extent {
                Some(cell + stride)
            } else if grid.periodic && extent > 1 {
                Some(cell + stride - width)
            } else {
                None
            };
            let minus = if along > 0 {
                Some(cell - stride)
            } else if grid.periodic && extent > 1 {
                Some(cell + width - stride)
            } else {
                None
            };
            for neighbour in [plus, minus].into_iter().flatten() {
                if mask.is_none_or(|m| m[neighbour]) {
                    out[cell] += (x[neighbour] - x[cell]) * inv_h2;
                }
            }
        }
        stride *= extent;
    }
}

/// Solve the spatially-coupled algebraic constraint (I - a*L_h) z = expr
/// over the whole grid by conjugate gradients (A is symmetric; SPD for
/// a >= 0, and for a < 0 whenever CG encounters no non-positive
/// curvature), to a residual of 1e-12 relative to `expr`, with the
/// algebraic values already in `values` as the warm start. `expr` is
/// evaluated per cell from the current (stage) differential state, so
/// callers invoke this after the differential stage values are set.
/// No-op for programs without a spatial law.
fn solve_spatial_algebraic(
    program: &Program,
    values: &mut [Vec<f64>],
    time: f64,
) -> Result<(), String> {
    let Some(spec) = &program.dae_spatial_spec else {
        return Ok(());
    };
    let index = spec.index;
    let a = spec.lap_coeff;
    let name = &program.fields[index].name;
    if !a.is_finite() || a == 0.0 {
        return Err(format!(
            "spatial algebraic coefficient for {name} must be finite and nonzero"
        ));
    }
    let cells = values[index].len();
    let mask = program.active_mask();
    let mut rhs = vec![0.0_f64; cells];
    {
        let state = State {
            grid: &program.grid,
            mask,
            time,
            fields: values,
        };
        for cell in 0..cells {
            if mask.is_none_or(|m| m[cell]) {
                rhs[cell] = state.value(&spec.expr, cell)?;
            }
        }
    }
    let mut x: Vec<f64> = values[index]
        .iter()
        .enumerate()
        .map(|(cell, &v)| if mask.is_none_or(|m| m[cell]) { v } else { 0.0 })
        .collect();
    let mut lap = vec![0.0_f64; cells];
    let mut ax = vec![0.0_f64; cells];
    let apply_a = |v: &[f64], out: &mut [f64], lap: &mut [f64]| {
        apply_laplacian(&program.grid, mask, v, lap);
        for cell in 0..cells {
            out[cell] = if mask.is_none_or(|m| m[cell]) {
                v[cell] - a * lap[cell]
            } else {
                0.0
            };
        }
    };
    apply_a(&x, &mut ax, &mut lap);
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, y)| b - y).collect();
    let tol = ALGEBRAIC_TOL * rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if tol == 0.0 {
        values[index].fill(0.0);
        return Ok(());
    }
    let mut rs = r.iter().map(|v| v * v).sum::<f64>();
    if rs.sqrt() > tol {
        let mut p = r.clone();
        let mut ap = vec![0.0_f64; cells];
        let max_iter = 10 * cells + 100;
        let mut converged = false;
        for _ in 0..max_iter {
            apply_a(&p, &mut ap, &mut lap);
            let pap: f64 = p.iter().zip(&ap).map(|(u, v)| u * v).sum();
            if !pap.is_finite() || pap <= 0.0 {
                return Err(format!(
                    "spatial algebraic CG for {name} at t={time} encountered non-positive curvature ({pap}); the Helmholtz operator is not positive definite for this coefficient/grid - use the physis_equations::dae::solve_semi_explicit library API"
                ));
            }
            let alpha = rs / pap;
            for cell in 0..cells {
                x[cell] += alpha * p[cell];
                r[cell] -= alpha * ap[cell];
            }
            let rs_new: f64 = r.iter().map(|v| v * v).sum();
            if rs_new.sqrt() <= tol {
                converged = true;
                break;
            }
            let beta = rs_new / rs;
            for cell in 0..cells {
                p[cell] = r[cell] + beta * p[cell];
            }
            rs = rs_new;
        }
        if !converged {
            return Err(format!(
                "spatial algebraic CG for {name} did not converge at t={time} (relative residual tolerance 1e-12)"
            ));
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "spatial algebraic CG for {name} produced non-finite values at t={time}"
        ));
    }
    values[index].copy_from_slice(&x);
    Ok(())
}

/// Dense Gaussian elimination with partial pivoting for the small
/// coupled per-cell Newton systems.
fn solve_pointwise_linear(jac: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>, String> {
    let m = rhs.len();
    let scale = jac
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale <= 0.0 || !scale.is_finite() {
        return Err("singular Jacobian".into());
    }
    let pivot_tol = 1e-12 * scale;
    let mut a: Vec<Vec<f64>> = jac
        .iter()
        .zip(rhs)
        .map(|(row, bi)| {
            let mut augmented = row.clone();
            augmented.push(*bi);
            augmented
        })
        .collect();
    for col in 0..m {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for (row, values) in a.iter().enumerate().take(m).skip(col + 1) {
            if values[col].abs() > best {
                best = values[col].abs();
                pivot_row = row;
            }
        }
        if best <= pivot_tol || !best.is_finite() {
            return Err("singular Jacobian".into());
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let pivot_value = a[col][col];
        let (head, tail) = a.split_at_mut(col + 1);
        let pivot_row_values = &head[col];
        for row_values in tail.iter_mut() {
            let factor = row_values[col] / pivot_value;
            if factor != 0.0 {
                for (target, source) in row_values
                    .iter_mut()
                    .skip(col)
                    .zip(pivot_row_values.iter().skip(col))
                {
                    *target -= factor * *source;
                }
            }
            row_values[col] = 0.0;
        }
    }
    let mut x = vec![0.0; m];
    for i in (0..m).rev() {
        let mut sum = a[i][m];
        for j in i + 1..m {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err("non-finite Newton step".into());
    }
    Ok(x)
}

fn run_core<F>(
    program: &Program,
    initial: Option<&[(String, Vec<f64>)]>,
    start_time: f64,
    steps_to_run: Option<usize>,
    observe: F,
) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    let snap = 8.0 * f64::EPSILON * (program.duration - start_time);
    run_core_seeded(
        program,
        initial,
        start_time,
        steps_to_run,
        observe,
        0.0,
        snap,
    )
    .map(|(solution, _)| solution)
}

fn run_core_seeded<F>(
    program: &Program,
    initial: Option<&[(String, Vec<f64>)]>,
    start_time: f64,
    steps_to_run: Option<usize>,
    observe: F,
    clock_error: f64,
    snap: f64,
) -> Result<(Solution, f64), String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    // Tensor classification dispatch: isotropic and thermoelasticity
    // delegate to the tensor library; other tensor laws are honestly not
    // executed by this finite-volume runtime.
    if let Some(spec) = &program.elasticity {
        if initial.is_some_and(|i| !i.is_empty()) {
            return Err("initial overrides are not supported for isotropic elasticity tensor programs (including thermoelastic dispatch, where the temperature field is frozen at its declared initial values); use the physis_equations::tensor::Elasticity2d library API directly".to_owned());
        }
        return Ok((
            run_elasticity(program, spec, start_time, steps_to_run, observe)?,
            0.0,
        ));
    }
    // DG classification dispatch: constant-coefficient periodic
    // linear advection delegates to the discontinuous Galerkin
    // solvers in physis-discir (degree 2; see `run_dg`). Overrides
    // are rejected, as for elasticity dispatch, so chunked session
    // drivers keep the direct path authoritative for these programs.
    if !matches!(
        program.advection_classification,
        AdvectionClassification::None
    ) {
        if initial.is_some_and(|i| !i.is_empty()) {
            return Err("initial overrides are not supported for DG-classified advection programs; use run() or the physis_discir::dg / dg2d library APIs directly".to_owned());
        }
        return Ok((run_dg(program, start_time, steps_to_run, observe)?, 0.0));
    }
    if matches!(
        program.tensor_classification,
        TensorClassification::TensorLaw { .. }
    ) {
        return Err("tensor-law program is classified as TensorLaw but is not executed by the finite-volume runtime; use the physis_equations::tensor::Elasticity2d library API for isotropic elasticity, or formulate scalar/vector evolution laws for this solver".to_owned());
    }
    let mut result = match initial {
        Some(initial) => initialize_with_overrides(program, start_time, initial)?,
        None => initialize(program, start_time, None)?,
    };
    // Consistent initialization: project the algebraic components onto
    // their pointwise constraints at the start time.
    solve_pointwise_algebraic(program, &mut result.values, start_time)?;
    solve_spatial_algebraic(program, &mut result.values, start_time)?;
    let mut final_clock_error = clock_error;
    if steps_to_run != Some(0) {
        let cap = steps_to_run.map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let mut work = Workspace::new(program, &result);
        final_clock_error = advance_seeded(
            program,
            &mut result,
            program.duration,
            cap,
            observe,
            &mut work,
            clock_error,
            snap,
        )?;
    }
    Ok((result, final_clock_error))
}

/// Execute an isotropic-, thermoelasticity, or anisotropic
/// elasticity program with [`crate::tensor::Elasticity2d`]; for
/// `AnisotropicElasticity2d` the simulator is seeded with the
/// program's Voigt stiffness matrix (stress output mapping
/// `[sxx, syy, sxy]` is unchanged). For `ThermoElastic2d` the temperature
/// field's declared initial values are loaded once and held frozen for the
/// whole mechanical run (coupled thermal evolution is future work via
/// composing the library API between steps); its solution entry therefore
/// stays at those initial values. The timestep is the program's fixed or
/// maximum `dt` when the solve block sets one, else half the library
/// stable step; the step count is the nominal count for that step size
/// (equal to [`total_steps`] for fixed-step programs), capped as usual.
/// Solution ordering follows `Program::fields` declaration order with
/// flattened per-node values: displacement `[ux, uy]`, velocity `[vx, vy]`,
/// stress `[sxx, syy, sxy]`, each x-fastest. Other (scalar) fields carry
/// their declared initial values in every cell.
fn run_elasticity<F>(
    program: &Program,
    spec: &ElasticitySpec,
    start_time: f64,
    steps_to_run: Option<usize>,
    mut observe: F,
) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    let grid = &program.grid;
    if grid.dim != 2 || !start_time.is_finite() || !(0.0..=program.duration).contains(&start_time) {
        return Err("isotropic elasticity dispatch requires a 2D program and a start time inside its duration".into());
    }
    let (nx, ny) = (grid.shape[0], grid.shape[1]);
    let cells = nx * ny;
    let mut sim = crate::tensor::Elasticity2d::new(
        nx,
        ny,
        grid.spacing[0],
        grid.spacing[1],
        spec.rho,
        spec.lambda,
        spec.mu,
    );
    if let Some(stiffness) = &spec.stiffness {
        sim.set_stiffness_matrix(stiffness)
            .map_err(|err| err.to_string())?;
    }
    sim.set_displacement(|_, _| spec.init);
    let state = State {
        grid,
        mask: program.mask.as_deref(),
        time: start_time,
        fields: &[],
    };
    let base: Vec<Vec<f64>> = program
        .fields
        .iter()
        .enumerate()
        .map(|(i, field)| {
            if i == spec.displacement || i == spec.stress || spec.velocity == Some(i) {
                Vec::new()
            } else {
                (0..cells)
                    .map(|c| state.value(&field.initial, c).unwrap_or(0.0))
                    .collect()
            }
        })
        .collect();
    if spec.temperature.is_some() {
        // Frozen-temperature slice: seed the thermal state from the scalar
        // temperature field's declared initial values (already evaluated
        // into `base`) and never update it during the mechanical run.
        sim.set_thermal_expansion(spec.alpha, spec.t_ref);
        if let Some(idx) = spec.temperature {
            sim.set_temperature(&base[idx]);
        }
    }
    let build = |sim: &crate::tensor::Elasticity2d| -> Vec<Vec<f64>> {
        program
            .fields
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if i == spec.displacement {
                    sim.displacement()
                        .iter()
                        .flat_map(|u| [u[0], u[1]])
                        .collect()
                } else if i == spec.stress {
                    let mut out = Vec::with_capacity(3 * cells);
                    for j in 0..ny {
                        for i2 in 0..nx {
                            let s = sim.stress(i2, j);
                            out.extend([s[0][0], s[1][1], s[0][1]]);
                        }
                    }
                    out
                } else if spec.velocity == Some(i) {
                    sim.velocity().iter().flat_map(|v| [v[0], v[1]]).collect()
                } else {
                    base[i].clone()
                }
            })
            .collect()
    };
    let initial_values = build(&sim);
    let volume: f64 = grid.spacing.iter().product();
    let initial_integrals: Vec<f64> = initial_values
        .iter()
        .map(|values| {
            if values.is_empty() {
                0.0
            } else {
                values.iter().sum::<f64>() * volume * cells as f64 / values.len() as f64
            }
        })
        .collect();
    let dt = elastic_step(program)?;
    let remaining = program.duration - start_time;
    let total = nominal_step_count(remaining, dt);
    let steps = steps_to_run.map_or(total, |cap| cap.min(total));
    let stable = sim.stable_dt();
    let mut result = Solution {
        integrator: program.integrator,
        values: initial_values,
        initial_integrals,
        steps: 0,
        time: start_time,
        max_courant: if stable > 0.0 { dt / stable } else { 0.0 },
    };
    let mut elapsed = 0.0;
    for step in 1..=steps {
        let h = dt.min(remaining - elapsed);
        if !(h.is_finite() && h > 0.0) {
            break;
        }
        sim.step(h);
        elapsed += h;
        result.values = build(&sim);
        result.steps = step;
        result.time = start_time + elapsed;
        observe(step, result.time, &result.values)?;
    }
    if steps > 0 && elapsed > 0.0 {
        result.time = start_time + elapsed;
    }
    Ok(result)
}

/// Execute a DG-classified constant-coefficient linear advection
/// program (`u_t + a . grad(u) = 0`, periodic) with the nodal DG
/// solvers from physis-discir at fixed degree 2 (see
/// [`AdvectionClassification`] for detection). Each grid cell is
/// one element; the field's declared initial cell values seed the
/// nodal values constant per element (the projection also used
/// for `run_with_initial_at(.., Some(0))` probes), and each cell's
/// result value is the LGL-weighted average of its element's
/// nodal values. The DG domains are `[0, L]` per axis, so the
/// physical grid origin is dropped (periodic translation
/// invariance). The nominal step is the program's fixed/maximum
/// `dt` when set, else the DG stable step; nominal steps are
/// subdivided internally by the solvers' stable steps (one
/// shortened final substep per nominal step when needed), and
/// `Solution::steps` counts nominal steps. A single-axis velocity
/// runs one `Dg1d` per fiber along that axis (fibers decouple
/// exactly); `Dg1d` requires a nonnegative speed, so a negative
/// velocity integrates the reflected fiber and reverses the
/// element averages back. Initial overrides are rejected by the
/// caller (`run_core_seeded`), mirroring elasticity dispatch.
fn run_dg<F>(
    program: &Program,
    start_time: f64,
    steps_to_run: Option<usize>,
    mut observe: F,
) -> Result<Solution, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    let grid = &program.grid;
    if !grid.periodic || program.mask.is_some() || program.fields.len() != 1 {
        return Err("DG dispatch requires a periodic, unmasked, single-field program".into());
    }
    if !start_time.is_finite() || !(0.0..=program.duration).contains(&start_time) {
        return Err("DG dispatch requires a start time inside its duration".into());
    }
    let cells = grid.shape.iter().product::<usize>();
    let init = initialize(program, start_time, None)?;
    let base = init.values[0].clone();
    let remaining = program.duration - start_time;
    let mut sim = match &program.advection_classification {
        AdvectionClassification::None => {
            return Err("DG dispatch reached without a DG classification".into());
        }
        AdvectionClassification::DgAdvection2d { velocity } => {
            if grid.dim != 2 {
                return Err("DgAdvection2d requires a 2D program".into());
            }
            let (nx, ny) = (grid.shape[0], grid.shape[1]);
            let lx = grid.shape[0] as f64 * grid.spacing[0];
            let ly = grid.shape[1] as f64 * grid.spacing[1];
            let mut solver = physis_discir::dg2d::Dg2d::new(nx, ny, 2, lx, ly, *velocity, 0.0)
                .map_err(|e| e.to_string())?;
            let per_element = solver.nodes_per_element();
            let mut calls = 0usize;
            solver.set_initial(|_, _| {
                let element = calls / per_element;
                calls += 1;
                base[element]
            });
            DgSim::Two(solver)
        }
        AdvectionClassification::DgAdvection1d { velocity, axis } => {
            let axis = *axis;
            if axis >= grid.dim {
                return Err("DgAdvection1d axis is outside the program grid".into());
            }
            let n = grid.shape[axis];
            let length = n as f64 * grid.spacing[axis];
            let reflected = *velocity < 0.0;
            let fiber_count = cells / n.max(1);
            let mut fibers = Vec::with_capacity(fiber_count);
            for fiber in 0..fiber_count {
                let fiber_cells = dg_fiber_cells(grid, axis, fiber);
                let mut values: Vec<f64> = fiber_cells.iter().map(|&cell| base[cell]).collect();
                if reflected {
                    values.reverse();
                }
                let mut solver = physis_discir::dg::Dg1d::new(n, 2, length, velocity.abs())
                    .map_err(|e| e.to_string())?;
                let per_element = solver.nodes_per_element();
                let mut calls = 0usize;
                solver.set_initial(|_| {
                    let element = calls / per_element;
                    calls += 1;
                    values[element]
                });
                fibers.push(DgFiber {
                    cells: fiber_cells,
                    sim: solver,
                });
            }
            DgSim::Fibers { fibers, reflected }
        }
    };
    let dg_dt = sim.stable_dt();
    if !dg_dt.is_finite() || dg_dt <= 0.0 {
        return Err("DG dispatch requires a positive finite stable step".into());
    }
    let nominal_dt = program
        .max_dt
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(dg_dt);
    let total = nominal_step_count(remaining, nominal_dt);
    let steps = steps_to_run.map_or(total, |cap| cap.min(total));
    let max_courant = if steps == 0 {
        0.0
    } else {
        let substep = nominal_dt.min(dg_dt);
        match &program.advection_classification {
            AdvectionClassification::DgAdvection1d { velocity, axis } => {
                velocity.abs() * substep / grid.spacing[*axis] * 4.0
            }
            AdvectionClassification::DgAdvection2d { velocity } => {
                (velocity[0].abs() + velocity[1].abs()) * substep
                    / grid.spacing[0].min(grid.spacing[1])
                    * 9.0
            }
            AdvectionClassification::None => 0.0,
        }
    };
    let mut result = Solution {
        integrator: init.integrator,
        values: init.values,
        initial_integrals: init.initial_integrals,
        steps: 0,
        time: start_time,
        max_courant,
    };
    let mut elapsed = 0.0;
    let mut cell_values = vec![0.0; cells];
    for step in 1..=steps {
        let target = if step == total {
            remaining
        } else {
            elapsed + nominal_dt
        };
        sim.run_until(target);
        elapsed = target;
        sim.cell_values(&mut cell_values);
        result.values[0].clone_from(&cell_values);
        result.steps = step;
        result.time = if step == total {
            program.duration
        } else {
            start_time + elapsed
        };
        observe(step, result.time, &result.values)?;
    }
    Ok(result)
}

/// One fiber of a `DgAdvection1d` dispatch: the cell indices along
/// the velocity axis (in axis order) and its `Dg1d` solver.
struct DgFiber {
    cells: Vec<usize>,
    sim: physis_discir::dg::Dg1d,
}

/// DG solver state behind [`run_dg`]: per-fiber 1D solvers for
/// single-axis velocity, or one 2D solver.
enum DgSim {
    Fibers {
        fibers: Vec<DgFiber>,
        reflected: bool,
    },
    Two(physis_discir::dg2d::Dg2d),
}

impl DgSim {
    fn stable_dt(&self) -> f64 {
        match self {
            DgSim::Fibers { fibers, .. } => fibers.first().map_or(f64::NAN, |fiber| fiber.sim.dt()),
            DgSim::Two(solver) => solver.dt(),
        }
    }

    fn run_until(&mut self, target: f64) {
        match self {
            DgSim::Fibers { fibers, .. } => {
                for fiber in fibers {
                    fiber.sim.run_until(target);
                }
            }
            DgSim::Two(solver) => solver.run_until(target),
        }
    }

    /// Write each cell's LGL-weighted element average into `out`.
    fn cell_values(&self, out: &mut [f64]) {
        match self {
            DgSim::Fibers { fibers, reflected } => {
                for fiber in fibers {
                    let weights = fiber.sim.lgl_weights();
                    let weight_sum: f64 = weights.iter().sum();
                    let nodes = fiber.sim.nodes_per_element();
                    let mut averages: Vec<f64> = fiber
                        .sim
                        .solution()
                        .chunks_exact(nodes)
                        .map(|nodal| {
                            nodal.iter().zip(weights).map(|(u, w)| u * w).sum::<f64>() / weight_sum
                        })
                        .collect();
                    if *reflected {
                        averages.reverse();
                    }
                    for (&cell, &average) in fiber.cells.iter().zip(&averages) {
                        out[cell] = average;
                    }
                }
            }
            DgSim::Two(solver) => {
                let (nx, ny) = solver.dims();
                let weights = solver.lgl_weights();
                let weight_sum: f64 = weights.iter().sum();
                let n = solver.nodes_per_direction();
                let per_element = solver.nodes_per_element();
                for ey in 0..ny {
                    for ex in 0..nx {
                        let base = (ey * nx + ex) * per_element;
                        let nodal = &solver.solution()[base..base + per_element];
                        let mut sum = 0.0;
                        for j in 0..n {
                            for i in 0..n {
                                sum += weights[i] * weights[j] * nodal[j * n + i];
                            }
                        }
                        out[ey * nx + ex] = sum / (weight_sum * weight_sum);
                    }
                }
            }
        }
    }
}

/// Cell indices of fiber `fiber` along `axis`, in increasing axis
/// order. Fibers are indexed by the remaining coordinates in
/// x-fastest mixed-radix order, so every cell lies on exactly one
/// fiber.
fn dg_fiber_cells(grid: &Grid, axis: usize, fiber: usize) -> Vec<usize> {
    let mut base = 0usize;
    let mut rest = fiber;
    for other in 0..grid.dim {
        if other == axis {
            continue;
        }
        let stride: usize = grid.shape[..other].iter().product();
        base += (rest % grid.shape[other]) * stride;
        rest /= grid.shape[other];
    }
    let stride: usize = grid.shape[..axis].iter().product();
    (0..grid.shape[axis]).map(|t| base + t * stride).collect()
}

/// Build the initial state at `time`, replacing named fields with complete
/// cell arrays. Replacement goes through the imported-state path so masked
/// cells and initial integrals follow the same rules as any imported state.
fn initialize_with_overrides(
    program: &Program,
    time: f64,
    initial: &[(String, Vec<f64>)],
) -> Result<Solution, String> {
    if initial.is_empty() {
        return initialize(program, time, None);
    }
    let cells = program
        .grid
        .shape
        .iter()
        .try_fold(1usize, |n, &m| n.checked_mul(m))
        .ok_or("grid cell count overflows")?;
    let declared = program
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect::<Vec<_>>();
    let mut values = initialize(program, time, None)?.values;
    let mut seen: Vec<&str> = Vec::with_capacity(initial.len());
    for (name, replacement) in initial {
        if seen.contains(&name.as_str()) {
            return Err(format!("duplicate initial field '{name}'"));
        }
        seen.push(name);
        let Some(id) = program.fields.iter().position(|f| &f.name == name) else {
            return Err(format!(
                "unknown initial field '{name}' (declared fields: {})",
                declared.join(", ")
            ));
        };
        if replacement.len() != cells {
            return Err(format!(
                "initial field '{name}' has {} values but the program grid has {cells} cells",
                replacement.len()
            ));
        }
        if replacement.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "initial field '{name}' contains a non-finite value"
            ));
        }
        values[id] = replacement.clone();
    }
    initialize(program, time, Some(values))
}

/// The timestep ceiling a run starts from: an explicit `max_dt`, else a
/// hundredth of the duration when time-dependent or implicit terms need
/// temporal resolution, else the whole duration. [`Workspace::new`] and
/// [`total_steps`] share this helper so their step counts cannot drift.
fn timestep_ceiling(program: &Program, time_resolution: bool, imex: bool) -> f64 {
    program.max_dt.unwrap_or(if time_resolution || imex {
        (program.duration / 100.0).max(f64::from_bits(1))
    } else {
        program.duration
    })
}

/// Steps needed to cover `duration` with a constant step of `dt` (the final
/// step clipped to the remainder), replicating the clock rounding and end
/// snap of `advance` for a constant dt sequence. Very large nominal counts
/// use the plain `duration / dt` ceiling instead of simulating the clock.
fn nominal_step_count(duration: f64, dt: f64) -> usize {
    if !duration.is_finite() || duration <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return 0;
    }
    if duration / dt > 10_000_000.0 {
        return (duration / dt).ceil() as usize;
    }
    let snap = 8.0 * f64::EPSILON * duration;
    let mut time = 0.0;
    let mut clock_error = 0.0;
    let mut steps = 0usize;
    while time < duration {
        let remaining = duration - time;
        let step = dt.min(remaining);
        let next = if remaining - step <= snap {
            duration
        } else {
            time + (step - clock_error)
        };
        if next <= time {
            return steps + 1;
        }
        clock_error = (next - time) - (step - clock_error);
        time = next;
        steps += 1;
    }
    steps
}

/// The number of steps a run of this program takes at its nominal timestep
/// ([`timestep_ceiling`]). For a fixed-timestep program every step uses
/// that timestep (the last clipped to the horizon), so this is the exact
/// step count of [`run`]. For a stability-limited program the advancing
/// step can be smaller than the ceiling, so this is the nominal ceiling
/// count and a run may take more, smaller steps. The integrator is
/// selected against the declared initial state, as at run time.
pub fn total_steps(program: &Program) -> usize {
    if program.elasticity.is_some()
        && let Ok(dt) = elastic_step(program)
    {
        return nominal_step_count(program.duration, dt);
    }
    let (_, time_resolution) = Rates::new(program);
    let imex = match initialize(program, 0., None) {
        Ok(solution) => solution.integrator != Integrator::Explicit,
        Err(_) => matches!(
            program.integrator,
            Integrator::Imex | Integrator::Newton | Integrator::GlobalNewton
        ),
    };
    let dt = timestep_ceiling(program, time_resolution, imex);
    nominal_step_count(program.duration, dt)
}

// Retain the spatial operator and stage buffers across exchange intervals.
pub(super) struct Workspace {
    operator: Operator,
    predicted: Vec<Vec<f64>>,
    first: Vec<Vec<f64>>,
    second: Vec<Vec<f64>>,
    /// Slopes of the third stage, present only when the program needs one.
    third: Option<Vec<Vec<f64>>>,
    line: implicit::Line,
    newton: Option<newton::Solver>,
    global: Option<Box<global::Solver>>,
    ceiling: f64,
}
impl Workspace {
    pub(super) fn new(program: &Program, result: &Solution) -> Self {
        let cells = program.grid.shape.iter().product();
        let (rows, time_resolution) = Rates::new(program);
        let integrator = result.integrator;
        let imex = integrator != Integrator::Explicit;
        let newton = (integrator == Integrator::Newton).then(|| newton::Solver::new(program));
        let global = (integrator == Integrator::GlobalNewton)
            .then(|| Box::new(global::Solver::new(program)));
        let only_implicit = imex
            && program.equations.iter().all(|eq| {
                (integrator.implicit_sources() || eq.source == Scalar::Const(0.0))
                    && eq
                        .terms
                        .iter()
                        .all(|t| integrator.implicit_term(t, eq.field))
            });
        let line = implicit::Line::default();
        let operator = Operator {
            integrator,
            rows,
            faces: Faces::new(if program.equations.iter().any(|e| !e.terms.is_empty()) {
                cells
            } else {
                0
            }),
            weights: vec![1.0; program.fields.len()],
            next: vec![0.0; program.fields.len()],
        };
        let predicted = result.values.clone();
        let first = if only_implicit {
            Vec::new()
        } else {
            vec![vec![0.0; cells]; program.equations.len()]
        };
        let second = first.clone();
        let third = (!only_implicit && has_feedback(program, integrator)).then(|| first.clone());
        // A stable step can still skip a time-dependent forcing entirely. Without
        // an explicit dt resolve changing sources or time-dependent coefficients
        // with at least 100 intervals.
        let ceiling = timestep_ceiling(program, time_resolution, imex);

        Self {
            operator,
            predicted,
            first,
            second,
            third,
            line,
            newton,
            global,
            ceiling,
        }
    }
}

pub(super) fn advance<F>(
    program: &Program,
    result: &mut Solution,
    end: f64,
    cap: Option<u32>,
    observe: F,
    work: &mut Workspace,
) -> Result<(), String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    // Large imported absolute times must not turn a sub-ULP step into a
    // jump over the entire requested exchange interval.
    let snap = 8.0 * f64::EPSILON * (end - result.time);
    advance_seeded(program, result, end, cap, observe, work, 0.0, snap).map(|_| ())
}

/// [`advance`] with the compensated clock seeded to `clock_error`
/// and the end-snap threshold seeded to `snap`; returns the final
/// compensated-clock error so a chunked driver can carry the replica
/// clock across legs bit-exactly.
#[allow(clippy::too_many_arguments)]
pub(super) fn advance_seeded<F>(
    program: &Program,
    result: &mut Solution,
    end: f64,
    cap: Option<u32>,
    mut observe: F,
    work: &mut Workspace,
    clock_error_seed: f64,
    snap: f64,
) -> Result<f64, String>
where
    F: FnMut(usize, f64, &[Vec<f64>]) -> Result<(), String>,
{
    let Workspace {
        operator,
        predicted,
        first,
        second,
        third,
        line,
        newton,
        global,
        ceiling,
    } = work;
    let line_implicit = matches!(operator.integrator, Integrator::Imex | Integrator::Newton);
    let only_implicit = first.is_empty();
    let limit = if program.fixed_dt {
        1.0
    } else {
        program.courant
    };
    // Compensate for rounding when adding many small steps to the clock.
    // Update the correction only after the predictor has been accepted.
    // A seeded leg starts from the carried replica correction so its
    // stage times match the uninterrupted run's.
    let mut clock_error = clock_error_seed;
    // Stage values must satisfy the pointwise algebraic constraints
    // before any right-hand side reads them (also covers callers that
    // reach `advance` without going through `run_core` initialization).
    solve_pointwise_algebraic(program, &mut result.values, result.time)?;
    solve_spatial_algebraic(program, &mut result.values, result.time)?;
    while result.time < end && cap.is_none_or(|cap| result.steps < cap as usize) {
        let remaining = end - result.time;
        let rate = operator.stage(program, &result.values, result.time, first)?;
        let mut dt = checked_step(ceiling.min(remaining), rate, limit, program.fixed_dt)?;
        // The predictor can increase a velocity, diffusivity or source rate.
        // Retry against the *same* old state if the second stage is stricter.
        let (next_time, courant) = loop {
            if cap.is_none() && remaining / dt >= usize::MAX as f64 {
                return Err(format!(
                    "estimated step count at dt={dt:e} exceeds the supported range; shorten the duration or set a step cap"
                ));
            }
            let time = if remaining - dt <= snap {
                end
            } else {
                result.time + (dt - clock_error)
            };
            if dt <= 0.0 || time <= result.time || !time.is_finite() {
                return Err(format!(
                    "cannot advance time from {} with timestep {dt}",
                    result.time
                ));
            }
            for (id, slope) in program.evolved().zip(first.iter()) {
                for ((out, &u), &du) in predicted[id].iter_mut().zip(&result.values[id]).zip(slope)
                {
                    *out = u + dt * du;
                    if !out.is_finite() {
                        return Err(format!(
                            "non-finite predictor for {}",
                            program.fields[id].name
                        ));
                    }
                }
            }
            // Solve the algebraic components at the predictor state
            // before the second stage right-hand side reads them.
            solve_pointwise_algebraic(program, predicted, time)?;
            solve_spatial_algebraic(program, predicted, time)?;
            let rate2 = operator.stage(program, predicted, time, second)?;
            let stable = checked_step(dt, rate2, limit, program.fixed_dt)?;
            if stable < dt {
                dt = stable.min(0.9 * dt);
                continue;
            }
            let Some(third) = third.as_deref_mut() else {
                break (time, dt * rate.max(rate2));
            };
            for ((id, da), db) in program.evolved().zip(first.iter()).zip(second.iter()) {
                let old = &result.values[id];
                for (((v, &u), &da), &db) in predicted[id].iter_mut().zip(old).zip(da).zip(db) {
                    *v = u + 0.25 * dt * (da + db);
                }
            }
            let middle = result.time + 0.5 * (dt - clock_error);
            solve_pointwise_algebraic(program, predicted, middle)?;
            solve_spatial_algebraic(program, predicted, middle)?;
            let rate3 = operator.stage(program, predicted, middle, third)?;
            let stable = checked_step(dt, rate3, limit, program.fixed_dt)?;
            if stable >= dt {
                break (time, dt * rate.max(rate2).max(rate3));
            }
            dt = stable.min(0.9 * dt);
        };
        // Preserve one common old state for all lagged coefficients.
        for (index, eq) in program.equations.iter().enumerate() {
            let id = eq.field;
            let out = &mut predicted[id];
            let old = &result.values[id];
            if only_implicit {
                out.copy_from_slice(old);
            } else {
                let slopes = first[index].iter().zip(&second[index]);
                if let Some(third) = third.as_deref() {
                    let slopes = slopes.zip(&third[index]);
                    for ((v, &u), ((&da, &db), &dc)) in out.iter_mut().zip(old).zip(slopes) {
                        *v = u + dt * ((da + db) / 6.0 + dc / 1.5);
                    }
                } else {
                    for ((v, &u), (&da, &db)) in out.iter_mut().zip(old).zip(slopes) {
                        *v = u + dt * (0.5 * da + 0.5 * db);
                    }
                }
            }
            if line_implicit {
                let state = State {
                    grid: &program.grid,
                    mask: program.active_mask(),
                    time: result.time,
                    fields: &result.values,
                };
                line.advance(&mut operator.faces, state, eq, dt, out)
                    .map_err(|e| format!("{}: {e}", program.fields[id].name))?;
            }
            if out.iter().any(|v| !v.is_finite()) {
                return Err(format!("non-finite state for {}", program.fields[id].name));
            }
        }
        if let Some(solver) = newton {
            solver.advance(program, predicted, next_time, dt)?;
        }
        if let Some(solver) = global {
            solver
                .advance(program, &mut operator.faces, predicted, next_time, dt)
                .map_err(|e| {
                    format!("global Newton at t={next_time}: {e}; try a smaller timestep")
                })?;
        }
        // Re-solve at the accepted state so the observed algebraic
        // values lie on the constraint manifold at the new time.
        solve_pointwise_algebraic(program, predicted, next_time)?;
        solve_spatial_algebraic(program, predicted, next_time)?;
        std::mem::swap(&mut result.values, predicted);
        result.max_courant = result.max_courant.max(courant);
        clock_error = (next_time - result.time) - (dt - clock_error);
        result.time = next_time;
        result.steps += 1;
        observe(result.steps, result.time, &result.values)?;
    }
    Ok(clock_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Equation, Field};
    use Scalar::{Const, Coord, Time};
    use std::f64::consts::{PI, TAU};

    fn product(a: Scalar, b: Scalar) -> Scalar {
        Scalar::Mul(Box::new(a), Box::new(b))
    }

    fn plan(shape: [usize; 3], initial: Scalar) -> Program {
        Program {
            mask: None,
            grid: Grid {
                dim: if shape[2] == 1 { 2 } else { 3 },
                shape,
                origin: [0.0; 3],
                spacing: shape.map(|n| 1.0 / n as f64),
                periodic: false,
            },
            fields: vec![Field {
                name: "u".into(),
                unit: "1".into(),
                initial,
            }],
            equations: vec![Equation {
                field: 0,
                source: Const(0.0),
                terms: vec![],
            }],
            algebraic_eliminated: vec![],
            derived: vec![],
            dae_pointwise: vec![],
            dae_residuals: vec![],
            dae_pointwise_indices: vec![],
            dae_spatial: None,
            dae_spatial_spec: None,
            tensor_classification: TensorClassification::None,
            elasticity: None,
            advection_classification: AdvectionClassification::None,
            duration: 1.0,
            courant: 0.5,
            max_dt: None,
            fixed_dt: false,
            diffusion_scheme: DiffusionScheme::default(),
            integrator: Integrator::default(),
        }
    }

    fn solve(p: &Program) -> Solution {
        run(p, None, |_, _, _| Ok(())).unwrap()
    }

    fn diffusion(coefficient: Scalar) -> Term {
        Term::Diffusion {
            scale: Const(1.0),
            coefficient,
            field: 0,
        }
    }

    #[test]
    fn source_exchange_is_simultaneous_and_independent_of_equation_order() {
        let mut p = plan([2, 3, 1], Const(1.0));
        p.fields.push(Field {
            name: "v".into(),
            unit: "1".into(),
            initial: Const(2.0),
        });
        p.equations[0].source = Scalar::Neg(Box::new(Scalar::Field(0)));
        p.equations.push(Equation {
            field: 1,
            source: Scalar::Field(0),
            terms: vec![],
        });
        let forward = solve(&p);
        p.equations.reverse();
        let reverse = solve(&p);
        assert_eq!(forward.values, reverse.values);
        assert_eq!(forward.steps, 100);
        assert_eq!(forward.time, 1.0);
        let u = forward.values[0][0];
        let v = forward.values[1][0];
        assert!((u - (-1.0f64).exp()).abs() < 1e-5);
        assert!((u + v - 3.0).abs() < 1e-14);

        p.max_dt = Some(0.5);
        let capped = run(&p, Some(1), |step, time, state| {
            assert_eq!((step, time), (1, 0.5));
            assert_eq!(state[0][0], 0.625);
            assert_eq!(state[1][0], 2.375);
            Ok(())
        })
        .unwrap();
        assert_eq!((capped.steps, capped.time), (1, 0.5));
    }

    #[test]
    fn unlike_field_units_do_not_force_a_vanishing_timestep() {
        // u' = 1e12 v, v' = -1e-12 u is an oscillator with unit frequency.
        let mut p = plan([1, 1, 1], Const(1.0));
        p.fields.push(Field {
            name: "v".into(),
            unit: "m".into(),
            initial: Const(0.0),
        });
        p.equations[0].source = product(Const(1e12), Scalar::Field(1));
        p.equations.push(Equation {
            field: 1,
            source: product(Const(-1e-12), Scalar::Field(0)),
            terms: vec![],
        });
        let s = run(&p, Some(101), |_, _, _| Ok(())).unwrap();
        assert_eq!(s.steps, 100);
        assert!((s.values[0][0] - 1.0f64.cos()).abs() < 2e-5);
        assert!((s.values[1][0] * 1e12 + 1.0f64.sin()).abs() < 2e-5);
    }

    /// u' = w, w' = f, with u starting at `initial` and w at rest.
    fn second_order_system(shape: [usize; 3], initial: Scalar) -> Program {
        let mut p = plan(shape, initial);
        p.fields.push(Field {
            name: "w".into(),
            unit: "1/s".into(),
            initial: Const(0.0),
        });
        p.equations[0].source = Scalar::Field(1);
        p.equations.push(Equation {
            field: 1,
            source: Const(0.0),
            terms: vec![],
        });
        p
    }

    #[test]
    fn an_undamped_oscillator_keeps_its_amplitude() {
        for integrator in [Integrator::Explicit, Integrator::Imex] {
            let mut p = second_order_system([2, 1, 1], Const(1.0));
            p.equations[1].source = product(Const(-4.0), Scalar::Field(0));
            p.integrator = integrator;
            p.duration = 100.0;
            // Large steps, so that any growth shows.
            p.max_dt = Some(0.25);
            let s = solve(&p);
            let amplitude = s.values[0][0].hypot(s.values[1][0] / 2.0);
            assert!((0.3..=1.0).contains(&amplitude), "{amplitude}");
            p.max_dt = Some(0.02);
            let s = solve(&p);
            assert!((s.values[0][0] - 200.0_f64.cos()).abs() < 1e-2);
        }
    }

    #[test]
    fn a_wave_does_not_grow_at_any_allowed_step() {
        for courant in [0.5, 1.0] {
            let bump = Scalar::Sin(Box::new(product(Const(100.0), Coord(0))));
            let wave = Scalar::Cos(Box::new(product(Const(TAU), Coord(0))));
            let initial = Scalar::Add(Box::new(wave), Box::new(product(Const(1e-6), bump)));
            let mut p = second_order_system([32, 2, 1], initial);
            p.grid.periodic = true;
            p.courant = courant;
            p.equations[1].terms.push(diffusion(Const(1.0)));
            p.duration = 40.0;
            let s = solve(&p);
            let largest = s.values[0].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(largest <= 1.0 + 1e-5, "CFL {courant}: {largest}");
        }
    }

    #[test]
    fn only_fields_that_feed_back_need_a_third_stage() {
        let mut p = second_order_system([4, 1, 1], Const(1.0));
        p.equations[1].source = Scalar::Neg(Box::new(Scalar::Field(1)));
        p.equations[0].terms.push(diffusion(Const(0.1)));
        assert_eq!(p.explicit_stages(Integrator::Explicit), 2);
        p.equations[1].source = Scalar::Neg(Box::new(Scalar::Field(0)));
        assert_eq!(p.explicit_stages(Integrator::Explicit), 3);
        assert_eq!(p.method(Integrator::Explicit), "SSP-RK3");
        // Solved together at the new time, the sources need no stages.
        assert_eq!(p.explicit_stages(Integrator::Newton), 2);
    }

    #[test]
    fn manufactured_neumann_diffusion_is_second_order() {
        let error = |n| {
            let mode = |axis| Scalar::Cos(Box::new(product(Const(PI), Coord(axis))));
            let mut p = plan([n, n, 1], product(mode(0), mode(1)));
            p.equations[0].terms.push(diffusion(Const(0.1)));
            p.duration = 0.2;
            let s = solve(&p);
            let amplitude = (-2.0 * PI * PI * 0.1 * p.duration).exp();
            let exact = |i| (PI * (i as f64 + 0.5) / n as f64).cos();
            assert!(s.max_courant <= 0.5 + 1e-14);
            assert!(s.values[0].iter().sum::<f64>().abs() < 1e-12);
            s.values[0]
                .iter()
                .enumerate()
                .map(|(i, &u)| (u - amplitude * exact(i % n) * exact(i / n)).abs())
                .fold(0.0_f64, f64::max)
        };
        let ratio = error(8) / error(16);
        assert!((3.7..4.5).contains(&ratio), "{ratio}");
    }

    #[test]
    fn periodic_z_diffusion_matches_the_discrete_eigenmode_in_3d() {
        let mut p = plan(
            [3, 4, 7],
            Scalar::Sin(Box::new(product(Const(TAU), Coord(2)))),
        );
        p.grid.periodic = true;
        p.equations[0].terms.push(diffusion(Const(0.01)));
        let s = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
        let z = -4.0 * 0.01 * 49.0 * (PI / 7.0).sin().powi(2) * s.time;
        for (i, &u) in s.values[0].iter().enumerate() {
            let exact =
                (TAU * (i as f64 / 12.0).floor() / 7.0 + PI / 7.0).sin() * (1.0 + z + 0.5 * z * z);
            assert!((u - exact).abs() < 2e-15);
        }
    }

    #[test]
    fn harmonic_face_conductivity_conserves_weighted_quantity() {
        let mut p = plan([2, 1, 1], Coord(0));
        p.grid.spacing[0] = 1.0;
        p.duration = 0.1;
        p.equations[0].terms.push(Term::Diffusion {
            field: 0,
            coefficient: product(Const(2.0), Coord(0)),
            scale: Scalar::Div(
                Box::new(Const(1.0)),
                Box::new(Scalar::Add(Box::new(Coord(0)), Box::new(Const(0.5)))),
            ),
        });
        let s = solve(&p);
        let (a, b) = (s.values[0][0], s.values[0][1]);
        // Conductivities 1 and 3, heat capacities 1 and 2. The internal
        // conductivity is 1.5, so the jump decays at 2.25 per second.
        assert!((a - (0.5 + 0.15 * (1.0 - 0.225 / 2.0))).abs() < 1e-15);
        assert!((a + 2.0 * b - 3.5).abs() < 1e-15);
        assert_eq!(s.initial_integrals, vec![2.0]);
    }

    #[test]
    fn periodic_upwind_handles_both_signs_and_both_forms() {
        for conservative in [true, false] {
            for (scale, speed) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)] {
                let mut p = plan([5, 2, 1], Coord(0));
                p.grid.periodic = true;
                p.courant = 1.0;
                p.equations[0].terms.push(Term::Advection {
                    scale: Const(scale),
                    velocity: [Const(speed), Const(0.0), Const(0.0)],
                    field: 0,
                    conservative,
                });
                let s = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
                // At unit CFL, Heun is the mean of the initial state and
                // the same state shifted by two cells in the flow direction.
                assert_eq!(s.time, 0.2);
                for (i, &u) in s.values[0].iter().enumerate() {
                    let j = (i + if scale * speed > 0.0 { 3 } else { 2 }) % 5;
                    assert!((u - (i % 5 + j + 1) as f64 * 0.1).abs() < 1e-15);
                }
                assert!((s.values[0].iter().sum::<f64>() - 5.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn closed_advection_and_advective_derivative_differ_when_velocity_diverges() {
        for conservative in [true, false] {
            let mut p = plan([8, 2, 1], Const(1.0));
            p.equations[0].terms.push(Term::Advection {
                scale: Const(1.0),
                field: 0,
                velocity: [Coord(0), Const(0.0), Const(0.0)],
                conservative,
            });
            let s = solve(&p);
            assert!((s.values[0].iter().sum::<f64>() - 16.0).abs() < 1e-13);
            if conservative {
                assert!(s.values[0][0] < 1.0 && s.values[0][7] > 1.0);
            } else {
                assert!(s.values[0].iter().all(|&x| x == 1.0));
            }
        }
    }

    #[test]
    fn cfl_is_checked_at_both_stages_and_rejected_trials_are_never_observed() {
        let mut p = plan([2, 1, 1], Coord(0));
        p.grid.spacing[0] = 1.0;
        p.equations[0].terms.push(diffusion(Time));
        p.max_dt = Some(1.0);
        let mut observed = 0;
        let s = run(&p, Some(1), |_, t, data| {
            observed += 1;
            assert_eq!(t, 0.5);
            assert_eq!(data[0], vec![0.625, 1.375]);
            Ok(())
        })
        .unwrap();
        assert_eq!(observed, 1);
        assert_eq!(s.max_courant, 0.25);
        p.fixed_dt = true;
        p.equations[0].terms[0] = diffusion(product(Const(2.0), Time));
        let error = run(&p, None, |_, _, _| panic!("unstable step observed")).unwrap_err();
        assert!(error.contains("CFL"));
    }

    #[test]
    fn decimal_time_steps_finish_without_a_spurious_final_frame() {
        let mut p = plan([1, 1, 1], Const(0.0));
        p.equations[0].source = Time;
        p.duration = 3.0;
        p.max_dt = Some(0.01);
        for fixed in [false, true] {
            p.fixed_dt = fixed;
            let s = solve(&p);
            assert_eq!((s.steps, s.time), (300, 3.0));
            assert!((s.values[0][0] - 4.5).abs() < 1e-13);
        }
    }

    #[test]
    fn zero_cap_clip_and_observer_failure() {
        let mut p = plan([1, 1, 1], Const(0.0));
        p.equations[0].source = Time;
        p.max_dt = Some(0.3);
        p.fixed_dt = true;
        let s = run(&p, Some(0), |_, _, _| panic!("observed despite cap")).unwrap();
        assert_eq!((s.steps, s.time), (0, 0.0));
        let s = solve(&p);
        assert_eq!((s.steps, s.time), (4, 1.0));
        assert!((s.values[0][0] - 0.5).abs() < 1e-15);
        let error = run(&p, None, |i, _, _| {
            assert_eq!(i, 1);
            Err("sink closed".to_owned())
        })
        .unwrap_err();
        assert_eq!(error, "sink closed");
    }

    #[test]
    fn initial_override_and_continuation_match_uninterrupted() {
        let mut p = plan([1, 1, 1], Const(0.0));
        p.equations[0].source = Time;
        p.duration = 1.0;
        p.max_dt = Some(0.3);
        p.fixed_dt = true;
        let full = solve(&p);
        assert_eq!((full.steps, full.time), (4, 1.0));
        assert_eq!(p.total_steps(), 4);
        assert_eq!(total_steps(&p), 4);
        assert_eq!(p.field_names().collect::<Vec<_>>(), vec!["u"]);

        let first = run(&p, Some(2), |_, _, _| Ok(())).unwrap();
        assert_eq!((first.steps, first.time), (2, 0.6));
        let seeded = [("u".to_owned(), first.values[0].clone())];
        let zero = run_with_initial_at(&p, &seeded, first.time, Some(0), |_, _, _| {
            panic!("observed despite zero steps")
        })
        .unwrap();
        assert_eq!((zero.steps, zero.time), (0, 0.6));
        assert_eq!(zero.values, first.values);
        assert_eq!(zero.initial_integrals, vec![first.values[0][0]]);

        let continued =
            run_with_initial_at(&p, &seeded, first.time, Some(2), |_, _, _| Ok(())).unwrap();
        assert_eq!((continued.steps, continued.time), (2, 1.0));
        let drift = (continued.values[0][0] - full.values[0][0]).abs();
        assert!(drift < 1e-12, "split drift {drift:e}");

        let one = run_with_initial(
            &p,
            &[("u".to_owned(), vec![0.0])],
            Some(1),
            |_, _, _| Ok(()),
        )
        .unwrap();
        assert_eq!((one.steps, one.time), (1, 0.3));

        let unknown =
            run_with_initial(
                &p,
                &[("nope".to_owned(), vec![0.0])],
                None,
                |_, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(
            unknown.contains("unknown initial field 'nope'"),
            "{unknown}"
        );
        let short = run_with_initial(&p, &[("u".to_owned(), vec![0.0, 0.0])], None, |_, _, _| {
            Ok(())
        })
        .unwrap_err();
        assert!(short.contains("initial field 'u' has 2 values"), "{short}");

        let mut decimal = plan([1, 1, 1], Const(0.0));
        decimal.duration = 3.0;
        decimal.max_dt = Some(0.01);
        assert_eq!(decimal.total_steps(), 300);
    }

    #[test]
    fn evolving_coefficients_limit_steps_even_with_prescribed_transport() {
        let mut p = plan([2, 1, 1], Const(1.0));
        p.grid.spacing[0] = 1.0;
        p.fields.push(Field {
            name: "v".into(),
            unit: "1".into(),
            initial: product(Const(20.0), Coord(0)),
        });
        // u_t = u * laplacian(v) with v=[10,30] and zero boundary flux
        // reduces to u_t=20u in one cell and u_t=-20u in the other.
        let u = Scalar::Field(0);
        p.equations[0].terms.push(Term::Diffusion {
            field: 1,
            scale: u.clone(),
            coefficient: Const(1.),
        });
        let result = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
        assert!((result.time - 0.025).abs() < 1e-15);
        assert_eq!(result.values[0], vec![1.625, 0.625]);
        assert_eq!(result.values[1], vec![10.0, 30.0]);

        p.fixed_dt = true;
        p.max_dt = Some(0.1);
        let unstable = |plan: &Program| {
            let msg = run(plan, None, |_, _, _| panic!("oversized step was accepted")).unwrap_err();
            assert!(msg.contains("CFL"), "{msg}");
        };
        unstable(&p);
        p.equations[0].terms[0] = Term::Diffusion {
            field: 1,
            scale: Const(1.0),
            coefficient: u.clone(),
        };
        unstable(&p);
        for conservative in [true, false] {
            p.equations[0].terms[0] = Term::Advection {
                field: 1,
                scale: Const(1.0),
                velocity: [u.clone(), Const(0.0), Const(0.0)],
                conservative,
            };
            unstable(&p);
        }
    }

    #[test]
    fn cyclic_conductivity_is_resolved_even_when_both_endpoints_vanish() {
        let mut p = plan([2, 1, 1], Coord(0));
        p.grid.spacing[0] = 1.0;
        let pulse = Scalar::Sin(Box::new(product(Const(PI), Time)));
        p.equations[0]
            .terms
            .push(diffusion(Scalar::Pow(Box::new(pulse), 2)));
        let s = solve(&p);
        // Jump' = -2 sin²(pi*t) jump, with time-integrated rate -1.
        assert_eq!(s.steps, 100);
        assert!((s.values[0][1] - s.values[0][0] - (-1.0f64).exp()).abs() < 1e-4);
    }

    #[test]
    fn tiny_step_horizons_and_unrepresentable_step_counts() {
        let mut p = plan([1, 1, 1], Const(0.0));
        p.equations[0].source = Const(1.0);
        p.duration = 1e-20;
        let s = solve(&p);
        assert_eq!((s.steps, s.time, s.values[0][0]), (1, 1e-20, 1e-20));
        p.max_dt = Some(1e-300);
        assert!(run(&p, None, |_, _, _| panic!("impossible count")).is_err());
        let capped = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
        assert_eq!(capped.time, 1e-300);

        let mut stiff = plan([2, 2, 1], Const(1.0));
        stiff.equations[0].terms.push(diffusion(Const(1e100)));
        let err = run(&stiff, None, |_, _, _| {
            panic!("unrepresentable iteration count")
        })
        .unwrap_err();
        assert!(err.contains("step cap"), "{err}");
        let capped = run(&stiff, Some(1), |_, _, _| Ok(())).unwrap();
        assert_eq!(capped.steps, 1);
        assert!(capped.time > 0.0 && capped.time < 1e-100);
    }

    #[test]
    fn singular_sensitivities_and_trial_stage_domain_failures_are_diagnosed() {
        let mut p = plan([2, 1, 1], Const(0.0));
        p.equations[0].source = Scalar::Sqrt(Box::new(Scalar::Field(0)));
        let error = run(&p, None, |_, _, _| panic!("singular derivative")).unwrap_err();
        assert!(
            error.contains("derivative") && error.contains("cell 0"),
            "{error}"
        );
        p.equations[0].source = Scalar::Div(
            Box::new(Const(1.0)),
            Box::new(Scalar::Sub(Box::new(Const(0.5)), Box::new(Time))),
        );
        p.max_dt = Some(0.5);
        let error = run(&p, None, |_, _, _| panic!("trial should fail")).unwrap_err();
        assert!(
            error.contains("division by zero") && error.contains("t=0.5"),
            "{error}"
        );
    }

    #[test]
    fn invalid_coefficients_and_nonfinite_arithmetic_fail_without_an_observation() {
        let error =
            |p: &Program| run(p, None, |_, _, _| panic!("invalid state observed")).unwrap_err();
        let mut p = plan([2, 3, 1], Const(0.0));
        p.equations[0].terms.push(diffusion(Const(-0.1)));
        assert!(error(&p).contains("negative diffusion"));
        p.equations[0].terms.clear();
        p.equations[0].source = Scalar::Div(Box::new(Const(1.0)), Box::new(Scalar::Field(0)));
        assert!(error(&p).contains("division by zero"));
        p.equations[0].source = Scalar::Ln(Box::new(Scalar::Field(0)));
        assert!(error(&p).contains("non-finite"));
        p.fields[0].initial = Scalar::Exp(Box::new(Const(1e10)));
        assert!(error(&p).contains("initial u"));
    }

    #[test]
    fn rates_bound_survives_weight_underflow_on_finite_coupled_system() {
        let rows = vec![
            Rates {
                sources: vec![(0, 1e-300), (1, 1e-300)],
                transport: Vec::new(),
            },
            Rates {
                sources: vec![(0, 1e300), (1, 1.0)],
                transport: Vec::new(),
            },
        ];
        let mut weights = vec![0.0; 2];
        let mut next = vec![0.0; 2];
        let bound = Rates::bound(&rows, &mut weights, &mut next).expect("finite bound");
        assert!(bound.is_finite() && bound > 0.0, "{bound}");
    }
}
