//! Unsplit backward Euler on local sources and every diffusion operator.
//! A time step uses one Newton iterate for the whole grid. The physical
//! residual uses the same shared face fluxes as the explicit scheme.
mod gmres;

use super::{Faces, State, dependencies, harmonic, harmonic_sensitivity};
use crate::{Program, Scalar, Term};
use gmres::{Gmres, Matrix};

// Columns are in equation order, then active cell order. Prescribed fields
// contribute values but no columns. The sparsity pattern follows the syntax.
struct Diffusion {
    term: usize,
    transported: Option<usize>,
    scale: Vec<usize>,
    coefficient: Vec<usize>,
}

struct Row {
    source: Vec<usize>,
    diffusion: Vec<Diffusion>,
}

impl Row {
    fn compile(p: &Program) -> Vec<Self> {
        let columns = |expr: &Scalar| {
            let mut fields = Vec::new();
            dependencies(expr, &mut fields);
            p.evolved()
                .enumerate()
                .filter_map(|(i, f)| fields.contains(&f).then_some(i))
                .collect()
        };
        p.equations
            .iter()
            .map(|eq| Self {
                source: columns(&eq.source),
                diffusion: eq
                    .terms
                    .iter()
                    .enumerate()
                    .filter_map(|(term, t)| {
                        let Term::Diffusion {
                            scale,
                            coefficient,
                            field,
                        } = t
                        else {
                            return None;
                        };
                        Some(Diffusion {
                            term,
                            transported: p.evolved().position(|id| id == *field),
                            scale: columns(scale),
                            coefficient: columns(coefficient),
                        })
                    })
                    .collect(),
            })
            .collect()
    }
}

pub(super) struct Solver {
    active: Vec<usize>,
    index: Vec<usize>,
    rows: Vec<Row>,
    rate: Vec<f64>,
    start: Vec<f64>,
    previous: Vec<f64>,
    rhs: Vec<f64>,
    scales: Vec<f64>,
    step: Vec<f64>,
    jacobian: Matrix,
    gmres: Gmres,
}

impl Solver {
    pub(super) fn new(p: &Program) -> Self {
        let cells = p.grid.shape.iter().product();
        let mut index = vec![usize::MAX; cells];
        let mut active = Vec::with_capacity(p.active_cells());
        for (cell, slot) in index.iter_mut().enumerate() {
            if p.active_mask().is_none_or(|m| m[cell]) {
                *slot = active.len();
                active.push(cell);
            }
        }
        let n = active.len() * p.equations.len();
        Self {
            active,
            index,
            rows: Row::compile(p),
            rate: vec![0.; cells],
            start: vec![0.; n],
            previous: vec![0.; n],
            rhs: vec![0.; n],
            scales: vec![0.; n],
            step: vec![0.; n],
            jacobian: Matrix::default(),
            gmres: Gmres::default(),
        }
    }

    // Store the negative residual for the linear solve. A norm at most one
    // satisfies *each* component tolerance, irrespective of the mesh size.
    fn residual(
        &mut self,
        p: &Program,
        faces: &mut Faces,
        state: State<'_>,
        dt: f64,
    ) -> Result<f64, String> {
        let mut norm = 0.0_f64;
        let n = self.active.len();
        for (i, eq) in p.equations.iter().enumerate() {
            for &cell in &self.active {
                self.rate[cell] = state.value(&eq.source, cell)?;
            }
            for d in &self.rows[i].diffusion {
                faces.accumulate(
                    &eq.terms[d.term],
                    eq.field,
                    state,
                    &mut self.rate,
                    None,
                    p.diffusion_scheme,
                )?;
            }
            for (j, &cell) in self.active.iter().enumerate() {
                let k = i * n + j;
                let u = state.fields[eq.field][cell];
                let r = dt * self.rate[cell] - (u - self.start[k]);
                if !r.is_finite() {
                    return Err(format!("non-finite residual in cell {cell}"));
                }
                let size = u.abs().max(self.start[k].abs());
                self.rhs[k] = r;
                self.scales[k] = size.max(0.01);
                norm = norm.max(r.abs() / (1e-14 + 1e-12 * size));
            }
        }
        Ok(norm)
    }

    fn direction(&mut self, p: &Program, state: State<'_>, dt: f64) -> Result<(), String> {
        let n = self.active.len();
        let a = &mut self.jacobian;
        a.clear();
        let derivative = |expr, cell, col: usize| {
            state
                .eval(expr, cell, Some(p.equations[col].field))
                .map(|(_, d)| d)
        };
        for (i, eq) in p.equations.iter().enumerate() {
            let row = &self.rows[i];
            for (j, &l) in self.active.iter().enumerate() {
                let k = i * n + j;
                self.previous[k] = state.fields[eq.field][l];
                a.add(k, 1.);
                for &col in &row.source {
                    a.add(col * n + j, -dt * derivative(&eq.source, l, col)?);
                }
                for d in &row.diffusion {
                    let Term::Diffusion {
                        scale,
                        coefficient,
                        field,
                    } = &eq.terms[d.term]
                    else {
                        unreachable!()
                    };
                    let u = &state.fields[*field];
                    let s = state.value(scale, l)?;
                    let kl = state.value(coefficient, l)?;
                    let mut divergence = 0.;
                    // Differentiate the row's outward flux with respect to
                    // both cell states. Two periodic faces can have the same
                    // neighbour and must both contribute to the derivative.
                    let mut stride = 1;
                    for axis in 0..p.grid.dim {
                        let width = stride * p.grid.shape[axis];
                        let h = p.grid.spacing[axis];
                        let factor = dt / h / h;
                        let mut face = |r: usize| -> Result<(), String> {
                            let neighbour = self.index[r];
                            if neighbour == usize::MAX || l == r {
                                return Ok(());
                            }
                            let kr = state.value(coefficient, r)?;
                            let weight = factor * harmonic(kl, kr);
                            let jump = u[r] - u[l];
                            divergence += weight * jump;
                            if let Some(col) = d.transported {
                                a.add(col * n + j, s * weight);
                                a.add(col * n + neighbour, -s * weight);
                            }
                            if kl != 0. || kr != 0. {
                                for &col in &d.coefficient {
                                    let dl = derivative(coefficient, l, col)?;
                                    let dr = derivative(coefficient, r, col)?;
                                    let b = -s * factor * jump;
                                    a.add(col * n + j, b * harmonic_sensitivity(kl, kr, dl, 0.));
                                    a.add(
                                        col * n + neighbour,
                                        b * harmonic_sensitivity(kl, kr, 0., dr),
                                    );
                                }
                            }
                            Ok(())
                        };
                        if l % width >= stride {
                            face(l - stride)?;
                        } else if p.grid.periodic {
                            face(l + width - stride)?;
                        }
                        if l % width < width - stride {
                            face(l + stride)?;
                        } else if p.grid.periodic {
                            face(l + stride - width)?;
                        }
                        stride = width;
                    }
                    for &col in &d.scale {
                        a.add(col * n + j, -divergence * derivative(scale, l, col)?);
                    }
                }
                a.finish_row(&self.scales, &mut self.rhs[k])
                    .map_err(|e| format!("{} in cell {l}: {e}", p.fields[eq.field].name))?;
            }
        }
        self.gmres.solve(a, &mut self.rhs, &mut self.step)
    }

    pub(super) fn advance(
        &mut self,
        p: &Program,
        faces: &mut Faces,
        fields: &mut [Vec<f64>],
        time: f64,
        dt: f64,
    ) -> Result<(), String> {
        let n = self.active.len();
        for (i, field) in p.evolved().enumerate() {
            for (j, &cell) in self.active.iter().enumerate() {
                self.start[i * n + j] = fields[field][cell];
            }
        }
        let state = State {
            grid: &p.grid,
            mask: p.active_mask(),
            time,
            fields: &[],
        };
        let mut norm = self.residual(p, faces, State { fields, ..state }, dt)?;
        if norm == 0. {
            return Ok(());
        }
        for _ in 0..32 {
            self.direction(p, State { fields, ..state }, dt)?;
            // Freeze the correction before evaluating trials. Each trial
            // recomputes the residual and overwrites the scaling workspace.
            for (step, &scale) in self.step.iter_mut().zip(&self.scales) {
                *step *= scale;
            }
            let mut damping = 1.;
            loop {
                let mut finite = true;
                for (i, field) in p.evolved().enumerate() {
                    for (j, &cell) in self.active.iter().enumerate() {
                        let k = i * n + j;
                        let trial = self.previous[k] + damping * self.step[k];
                        finite &= trial.is_finite();
                        fields[field][cell] = trial;
                    }
                }
                if finite && let Ok(next) = self.residual(p, faces, State { fields, ..state }, dt) {
                    if next <= 1. {
                        return Ok(());
                    }
                    if next < norm {
                        norm = next;
                        break;
                    }
                }
                damping *= 0.5;
                if damping < 1. / 65536. {
                    return Err("damped iteration failed to decrease residual".into());
                }
            }
        }
        Err("no convergence after 32 iterations".into())
    }
}
