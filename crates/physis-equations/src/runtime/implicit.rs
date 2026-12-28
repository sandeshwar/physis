//! Directionally split backward Euler solves for diagonal diffusion.
//! Keep the harmonic face conductivity of the explicit discretization.
//! A line solve costs O(n) for either boundary type and has no iterations.
use super::{Faces, State, harmonic};
use crate::{DiffusionScheme, Equation, Integrator, Program, Scalar, Term};

pub(super) fn self_diffusion(term: &Term, output: usize) -> bool {
    matches!(term, Term::Diffusion { field, .. } if *field == output)
}

pub(super) fn select(p: &Program, values: &[Vec<f64>], time: f64) -> Result<Integrator, String> {
    if p.diffusion_scheme == DiffusionScheme::LimitedFourthOrder {
        if matches!(
            p.integrator,
            Integrator::Imex | Integrator::Newton | Integrator::GlobalNewton
        ) {
            return Err("IMEX and both Newton methods require second_order diffusion".to_owned());
        }
        return Ok(Integrator::Explicit);
    }
    if p.integrator != Integrator::Auto {
        return Ok(p.integrator);
    }
    // Compare a conservative initial outflow estimate with the target
    // interval. Harmonic conductivity is at most twice the local value.
    // Constant diffusion admits a tighter estimate, exact on a uniform box.
    let state = State {
        grid: &p.grid,
        mask: p.active_mask(),
        time,
        fields: values,
    };
    let dt = p.max_dt.unwrap_or(p.duration / 100.).min(p.duration);
    let mut stencil = 0.;
    for axis in 0..p.grid.dim {
        let n = p.grid.shape[axis];
        let h = p.grid.spacing[axis];
        if n > 1 {
            let neighbours = if n == 2 && !p.grid.periodic { 1. } else { 2. };
            stencil += neighbours / h / h;
        }
    }
    for eq in &p.equations {
        let mut diffusivity = 0.;
        for term in &eq.terms {
            if let Term::Diffusion {
                scale,
                coefficient,
                field,
            } = term
                && *field == eq.field
            {
                diffusivity += match (scale, coefficient) {
                    (Scalar::Const(s), Scalar::Const(k)) => s * k,
                    _ => {
                        let mut bound = 0_f64;
                        for i in 0..values[*field].len() {
                            bound = bound
                                .max(2. * state.value(scale, i)? * state.value(coefficient, i)?);
                        }
                        bound
                    }
                };
            }
        }
        if dt * diffusivity * stencil > p.courant {
            return Ok(Integrator::Imex);
        }
    }
    Ok(Integrator::Explicit)
}

// After forward elimination, row i represents
// u_i = y_i + upper_i * u_(i+1) + wrap_i * u_last,
// y_i = inverse_i * rhs_i + lower_i * y_(i-1).
#[derive(Clone, Copy, Default)]
struct Row {
    inverse: f64,
    lower: f64,
    upper: f64,
    wrap: f64,
    // Product of all upper factors before i. For a periodic line this
    // propagates y_i to the first row, which couples back to the last.
    product: f64,
}

#[derive(Default)]
pub(super) struct Line {
    rows: Vec<Row>,
}

impl Line {
    // A row of the original system has (-a, 1+a+b, -b). Track the
    // complement 1-upper-wrap separately to avoid catastrophic cancellation
    // as the diffusion number grows. All pivots are positive for a,b >= 0.
    fn factor(
        &mut self,
        n: usize,
        mut rates: impl FnMut(usize) -> (f64, f64),
    ) -> Result<(), String> {
        self.rows.resize(n, Row::default());
        let mut complement = 0.;
        let mut wrap = 1.;
        let mut product = 1.;
        let mut total = 0.;
        for (i, row) in self.rows.iter_mut().enumerate() {
            let (a, b) = rates(i);
            let partial = 1. + a * complement;
            let pivot = if i == n - 1 {
                // Both neighbours of the final cell are now expressed
                // through that cell and the already eliminated right sides.
                partial + b * total
            } else {
                partial + b + a * wrap
            };
            if !pivot.is_finite() || pivot < 1. {
                return Err("implicit diffusion number outside numerical range".to_owned());
            }
            let inverse = pivot.recip();
            complement = partial * inverse;
            wrap *= a * inverse;
            *row = Row {
                inverse,
                lower: a * inverse,
                upper: b * inverse,
                wrap,
                product,
            };
            total += product * complement;
            product *= row.upper;
        }
        Ok(())
    }

    fn solve(&self, field: &mut [f64], base: usize, stride: usize) {
        let last = self.rows.len() - 1;
        let mut previous = 0.;
        let mut first = 0.;
        for (i, row) in self.rows[..last].iter().enumerate() {
            let value = &mut field[base + i * stride];
            *value = row.inverse * *value + row.lower * previous;
            first += row.product * *value;
            previous = *value;
        }
        let row = self.rows[last];
        let end = base + last * stride;
        let anchor = row.inverse * field[end] + row.lower * previous + row.upper * first;
        field[end] = anchor;
        let mut next = anchor;
        for (i, row) in self.rows[..last].iter().enumerate().rev() {
            let value = &mut field[base + i * stride];
            *value += row.upper * next + row.wrap * anchor;
            next = *value;
        }
    }

    pub(super) fn advance(
        &mut self,
        faces: &mut Faces,
        state: State<'_>,
        equation: &Equation,
        dt: f64,
        out: &mut [f64],
    ) -> Result<(), String> {
        let g = state.grid;
        for term in &equation.terms {
            let Term::Diffusion {
                scale,
                coefficient,
                field,
            } = term
            else {
                continue;
            };
            if *field != equation.field {
                continue;
            }
            // A zero harmonic coefficient on every masked cell splits each
            // line into insulated intervals, even at a periodic seam.
            let constant = if let (Scalar::Const(s), Scalar::Const(k)) = (scale, coefficient)
                && state.mask.is_none()
            {
                if *s < 0. || *k < 0. {
                    return Err("negative diffusion".to_owned());
                }
                Some(s * k)
            } else {
                for i in 0..out.len() {
                    faces.scale[i] = state.value(scale, i)?;
                    faces.coefficient[i] = state.value(coefficient, i)?;
                    if faces.scale[i] < 0. || faces.coefficient[i] < 0. {
                        return Err(format!(
                            "negative diffusion in cell {i} at t={}",
                            state.time
                        ));
                    }
                }
                None
            };
            let mut stride = 1;
            for axis in 0..g.dim {
                let n = g.shape[axis];
                if n == 1 {
                    continue;
                }
                let width = n * stride;
                let dt_h2 = dt / g.spacing[axis] / g.spacing[axis];
                if let Some(d) = constant {
                    // Constant coefficients give identical factors for
                    // every parallel line in this direction.
                    let rate = d * dt_h2;
                    self.factor(n, |i| {
                        (
                            if i > 0 || g.periodic { rate } else { 0. },
                            if i + 1 < n || g.periodic { rate } else { 0. },
                        )
                    })?;
                }
                for block in (0..out.len()).step_by(width) {
                    for base in block..block + stride {
                        if constant.is_none() {
                            self.factor(n, |i| {
                                let l = base + i * stride;
                                let rate = |r| {
                                    faces.scale[l]
                                        * harmonic(faces.coefficient[l], faces.coefficient[r])
                                        * dt_h2
                                };
                                let a = if i > 0 {
                                    rate(l - stride)
                                } else if g.periodic {
                                    rate(base + width - stride)
                                } else {
                                    0.
                                };
                                let b = if i + 1 < n {
                                    rate(l + stride)
                                } else if g.periodic {
                                    rate(base)
                                } else {
                                    0.
                                };
                                (a, b)
                            })?;
                        }
                        self.solve(out, base, stride);
                    }
                }
                stride = width;
            }
        }
        Ok(())
    }
}
