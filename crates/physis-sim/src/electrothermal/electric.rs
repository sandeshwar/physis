//! Warm-started Jacobi preconditioned conjugate gradients. All rows refer
//! to cell centres. Eliminate the electrodes half a cell beyond the end rows.

use super::{KahanSum, Sample, State, positive};

#[derive(Default)]
pub(super) struct Workspace {
    rho: Vec<f64>,
    edge: Vec<[f64; 3]>,
    diagonal: Vec<f64>,
    residual: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
}

impl Workspace {
    pub(super) fn solve(&mut self, s: &Sample, state: &mut State) -> Result<(), String> {
        let n = state.temperature.len();
        self.rho.resize(n, 0.);
        for ((rho, m), &t) in self.rho.iter_mut().zip(&s.material).zip(&state.temperature) {
            *rho = (1. + m.coefficient * (t - m.reference)) / m.conductivity;
            if !positive(t) || !positive(*rho) {
                return Err("nonpositive or unresolved temperature or resistivity".into());
            }
        }
        let nx = s.shape[0];
        if s.volts == 0. {
            state.potential.fill(0.);
            state.current = 0.;
            state.heating.fill(0.);
            return Ok(());
        }
        if self.rho[..n - nx] == self.rho[nx..] {
            // A laterally uniform stack of layers is a series circuit. In
            // particular homogeneous grids need no iterative solver storage.
            let dx = s.spacing[0];
            let density = s.volts / (dx * KahanSum::sum_of(self.rho[..nx].iter().copied()));
            let mut drop = KahanSum::new();
            for i in 0..nx {
                let local = self.rho[i] * density;
                let half = local * dx * 0.5;
                drop.add(half);
                state.potential[i] = s.volts - drop.value();
                drop.add(half);
                state.heating[i] = density * local;
            }
            for base in (nx..n).step_by(nx) {
                state.potential.copy_within(..nx, base);
                state.heating.copy_within(..nx, base);
            }
            state.current = density * (s.volume / dx) * (n / nx) as f64;
        } else {
            self.general(s, state)?;
        }
        let input = state.current * s.volts;
        let output = KahanSum::sum_of(state.heating.iter().map(|q| q * s.volume));
        if !positive(input)
            || !output.is_finite()
            || (output - input).abs() > 1e-7 * input
            || state.potential.iter().any(|v| !v.is_finite())
        {
            return Err("electrical power balance failed or out of range".into());
        }
        Ok(())
    }

    fn general(&mut self, s: &Sample, state: &mut State) -> Result<(), String> {
        let Self {
            rho,
            edge,
            diagonal,
            residual: r,
            direction: p,
            product: ap,
        } = self;
        let n = rho.len();
        let nx = s.shape[0];
        let dx = s.spacing[0];
        edge.resize(n, [0.; 3]);
        for a in [&mut *diagonal, &mut *r, &mut *p, &mut *ap] {
            a.resize(n, 0.);
        }
        diagonal.fill(0.);
        s.faces(|i, j, a| {
            let g = 1. / ((0.5 * rho[i] + 0.5 * rho[j]) * s.spacing[a].powi(2));
            edge[i][a] = g;
            diagonal[i] += g;
            diagonal[j] += g;
        });
        let contact = |i: usize| 2. / (rho[i] * dx * dx);
        let mut rhs_norm2 = 0.;
        for i in (0..n).step_by(nx) {
            let j = i + nx - 1;
            diagonal[i] += contact(i);
            diagonal[j] += contact(j);
            rhs_norm2 += (contact(i) * s.volts).powi(2);
        }
        if !positive(rhs_norm2) || !diagonal.iter().all(|&d| positive(d)) {
            return Err("electrical conductances out of range".into());
        }
        let apply = |x: &[f64], y: &mut [f64]| {
            y.fill(0.);
            s.faces(|i, j, a| {
                let flux = edge[i][a] * (x[i] - x[j]);
                y[i] += flux;
                y[j] -= flux;
            });
            for i in (0..n).step_by(nx) {
                let j = i + nx - 1;
                y[i] += contact(i) * x[i];
                y[j] += contact(j) * x[j];
            }
        };
        let v = &mut state.potential;
        apply(v, r);
        for i in (0..n).step_by(nx) {
            r[i] -= contact(i) * s.volts;
        }
        let mut previous = 0.;
        let mut steps = 0;
        let bound = (1e-12_f64).powi(2) * rhs_norm2;
        while dot(r, r) > bound {
            if steps >= 4096 {
                return Err("electrical potential iteration limit".into());
            }
            let rr: f64 = r.iter().zip(&*diagonal).map(|(&u, &d)| u * (u / d)).sum();
            if !positive(rr) {
                return Err("potential residual out of range".into());
            }
            let beta = if steps == 0 { 0. } else { rr / previous };
            for i in 0..n {
                p[i] = beta * p[i] - r[i] / diagonal[i];
            }
            apply(p, ap);
            let alpha = rr / dot(p, ap);
            if !positive(alpha) {
                return Err("potential solve breakdown".into());
            }
            for i in 0..n {
                v[i] += alpha * p[i];
                r[i] += alpha * ap[i];
            }
            previous = rr;
            steps += 1;
        }
        let q = &mut state.heating;
        q.fill(0.);
        s.faces(|i, j, a| {
            // Equal half lengths carry the same normal current density.
            // Deposit each half's loss according to its own resistance.
            let current = edge[i][a] * (v[i] - v[j]) * s.spacing[a];
            let square = 0.5 * current * current;
            q[i] += square * rho[i];
            q[j] += square * rho[j];
        });
        let mut inlet = KahanSum::new();
        for i in (0..n).step_by(nx) {
            let j = i + nx - 1;
            let drop = s.volts - v[i];
            inlet.add(contact(i) * drop * s.volume);
            q[i] += contact(i) * drop * drop;
            q[j] += contact(j) * v[j] * v[j];
        }
        state.current = inlet.value();
        Ok(())
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
