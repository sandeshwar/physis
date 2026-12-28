//! Backward Euler on the coupled local sources. Use the same analytic
//! expression derivatives as the explicit stability estimate. Spatial
//! updates have already been applied to the common right-hand side.
use super::{State, dependencies};
use crate::{Program, Scalar};

struct Row {
    equation: usize,
    field: usize,
    // Only differentiate terms that contain this unknown.
    columns: Vec<usize>,
}

pub(super) struct Solver {
    rows: Vec<Row>,
    start: Vec<f64>,
    previous: Vec<f64>,
    residual: Vec<f64>,
    jacobian: Vec<f64>,
    step: Vec<f64>,
}

impl Solver {
    pub(super) fn new(p: &Program) -> Self {
        let mut rows = Vec::new();
        for (equation, eq) in p.equations.iter().enumerate() {
            if eq.source != Scalar::Const(0.) {
                rows.push(Row {
                    equation,
                    field: eq.field,
                    columns: Vec::new(),
                });
            }
        }
        let fields: Vec<_> = rows.iter().map(|r| r.field).collect();
        for row in &mut rows {
            let mut ids = Vec::new();
            dependencies(&p.equations[row.equation].source, &mut ids);
            row.columns = fields
                .iter()
                .enumerate()
                .filter_map(|(j, f)| ids.contains(f).then_some(j))
                .collect();
        }
        let n = rows.len();
        Self {
            rows,
            start: vec![0.; n],
            previous: vec![0.; n],
            residual: vec![0.; n],
            jacobian: vec![0.; n * n],
            step: vec![0.; n],
        }
    }

    /// Evaluate the residual using a *single* snapshot of all fields.
    /// Scale by each component's own SI magnitude to accommodate unlike units.
    fn residual(
        &mut self,
        p: &Program,
        state: State<'_>,
        cell: usize,
        dt: f64,
    ) -> Result<f64, String> {
        let mut norm = 0.0_f64;
        for (i, row) in self.rows.iter().enumerate() {
            let u = state.fields[row.field][cell];
            let old = self.start[i];
            let source = &p.equations[row.equation].source;
            let r = (u - old) - dt * state.value(source, cell)?;
            if !r.is_finite() {
                return Err("non-finite source residual".into());
            }
            self.residual[i] = r;
            let tol = 1e-14 + 1e-12 * old.abs().max(u.abs());
            norm = norm.max(r.abs() / tol);
        }
        Ok(norm)
    }

    fn direction(
        &mut self,
        p: &Program,
        state: State<'_>,
        cell: usize,
        dt: f64,
    ) -> Result<(), String> {
        let n = self.rows.len();
        for (i, row) in self.rows.iter().enumerate() {
            let source = &p.equations[row.equation].source;
            let a = &mut self.jacobian[i * n..(i + 1) * n];
            a.fill(0.);
            a[i] = 1.;
            for &j in &row.columns {
                let (_, d) = state.eval(source, cell, Some(self.rows[j].field))?;
                a[j] -= dt * d;
            }
            // Scale rows before partial pivoting. The diagonal of I-dt*J
            // can be zero even when the local system is nonsingular.
            let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            if !scale.is_finite() || scale == 0. {
                return Err("singular or non-finite source Jacobian".into());
            }
            for v in a {
                *v /= scale;
            }
            self.step[i] = -self.residual[i] / scale;
        }
        solve(&mut self.jacobian, &mut self.step)
    }

    pub(super) fn advance(
        &mut self,
        p: &Program,
        fields: &mut [Vec<f64>],
        time: f64,
        dt: f64,
    ) -> Result<(), String> {
        if self.rows.is_empty() {
            return Ok(());
        }
        for cell in 0..fields[0].len() {
            if p.active_mask().is_some_and(|m| !m[cell]) {
                continue;
            }
            self.cell(p, fields, time, cell, dt).map_err(|e| {
                format!("Newton solve in cell {cell} at t={time}: {e}; try a smaller timestep")
            })?;
        }
        Ok(())
    }

    fn cell(
        &mut self,
        p: &Program,
        fields: &mut [Vec<f64>],
        time: f64,
        cell: usize,
        dt: f64,
    ) -> Result<(), String> {
        let grid = &p.grid;
        let mask = p.active_mask();
        for (v, row) in self.start.iter_mut().zip(&self.rows) {
            *v = fields[row.field][cell];
        }
        let mut norm = self.residual(
            p,
            State {
                grid,
                mask,
                time,
                fields,
            },
            cell,
            dt,
        )?;
        // Even tiny increments matter if the same forcing acts over many
        // steps. Skip the first correction only at an exact fixed point.
        if norm == 0. {
            return Ok(());
        }
        for _ in 0..32 {
            self.direction(
                p,
                State {
                    grid,
                    mask,
                    time,
                    fields,
                },
                cell,
                dt,
            )?;
            for (v, row) in self.previous.iter_mut().zip(&self.rows) {
                *v = fields[row.field][cell];
            }
            // Invalid trial points (for example a log of a negative
            // concentration) must not be committed or exposed to observers.
            let mut damping = 1.;
            loop {
                let mut finite = true;
                for (i, row) in self.rows.iter().enumerate() {
                    let trial = self.previous[i] + damping * self.step[i];
                    fields[row.field][cell] = trial;
                    finite &= trial.is_finite();
                }
                if finite
                    && let Ok(next) = self.residual(
                        p,
                        State {
                            grid,
                            mask,
                            time,
                            fields,
                        },
                        cell,
                        dt,
                    )
                {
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

fn solve(a: &mut [f64], b: &mut [f64]) -> Result<(), String> {
    let n = b.len();
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[pivot * n + k].abs() {
                pivot = i;
            }
        }
        if a[pivot * n + k].abs() <= f64::EPSILON * n as f64 {
            return Err("singular source Jacobian".into());
        }
        if pivot != k {
            for j in k..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
        }
        for i in k + 1..n {
            let factor = a[i * n + k] / a[k * n + k];
            if factor == 0. {
                continue;
            }
            for j in k + 1..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[i * n + j] * b[j];
        }
        b[i] /= a[i * n + i];
        if !b[i].is_finite() {
            return Err("non-finite Newton correction".into());
        }
    }
    Ok(())
}
