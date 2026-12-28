//! Restarted GMRES for the generally nonsymmetric finite-volume Jacobian.
//! Reuse the sparse row storage and allocate basis vectors only as needed.
//! A restart bounds the number of stored vectors independently of grid size.
const RESTART: usize = 20;
const CYCLES: usize = 50;

#[derive(Default)]
pub(super) struct Matrix {
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl Matrix {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.offsets.clear();
        self.offsets.push(0);
    }

    pub(super) fn add(&mut self, column: usize, value: f64) {
        if value == 0. {
            return;
        }
        let start = *self.offsets.last().unwrap();
        if let Some((_, v)) = self.entries[start..].iter_mut().find(|(j, _)| *j == column) {
            *v += value;
        } else {
            self.entries.push((column, value));
        }
    }

    // Scale columns by solution magnitudes, then equilibrate the rows.
    // A null diagonal is legal for a coupled, invertible Jacobian.
    pub(super) fn finish_row(&mut self, scales: &[f64], rhs: &mut f64) -> Result<(), String> {
        let start = *self.offsets.last().unwrap();
        let entries = &mut self.entries[start..];
        let mut max = 0.0_f64;
        for (j, v) in entries.iter_mut() {
            *v *= scales[*j];
            if !v.is_finite() {
                return Err("non-finite Jacobian entry".into());
            }
            max = max.max(v.abs());
        }
        if max == 0. {
            return Err("singular Jacobian with a zero row".into());
        }
        for (_, v) in entries {
            *v /= max;
        }
        *rhs /= max;
        if !rhs.is_finite() {
            return Err("non-finite scaled residual".into());
        }
        self.offsets.push(self.entries.len());
        Ok(())
    }

    fn apply(&self, x: &[f64], out: &mut [f64]) {
        for (v, bounds) in out.iter_mut().zip(self.offsets.windows(2)) {
            *v = self.entries[bounds[0]..bounds[1]]
                .iter()
                .map(|&(j, a)| a * x[j])
                .sum();
        }
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

#[derive(Default)]
pub(super) struct Gmres {
    basis: Vec<Vec<f64>>,
    work: Vec<f64>,
}

impl Gmres {
    // Solve to a relative tolerance. The caller measures the full physical
    // residual after the correction, independently of this inner stopping test.
    pub(super) fn solve(
        &mut self,
        a: &Matrix,
        rhs: &mut [f64],
        step: &mut [f64],
    ) -> Result<(), String> {
        let n = step.len();
        let scale = rhs.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale == 0. {
            return Err("scaled Newton residual underflowed".into());
        }
        for v in &mut *rhs {
            *v /= scale;
        }
        step.fill(0.);
        self.work.resize(n, 0.);
        self.work.copy_from_slice(rhs);
        let mut beta = norm(rhs);
        let target = 1e-8 * beta;
        for _ in 0..CYCLES {
            let mut h = [[0.; RESTART]; RESTART + 1];
            let mut rotations = [(0., 0.); RESTART];
            let mut g = [0.; RESTART + 1];
            g[0] = beta;
            let mut used = 0;
            for k in 0..RESTART.min(n) {
                if self.basis.len() == k {
                    self.basis.push(vec![0.; n]);
                }
                for (v, &w) in self.basis[k].iter_mut().zip(&self.work) {
                    *v = w / beta;
                }
                a.apply(&self.basis[k], &mut self.work);
                let initial = norm(&self.work);
                // Modified Gram-Schmidt. Reorthogonalize after significant
                // cancellation to avoid spurious convergence on stiff systems.
                for pass in 0..2 {
                    for (j, v) in self.basis[..=k].iter().enumerate() {
                        let coeff = dot(v, &self.work);
                        h[j][k] += coeff;
                        for (w, &x) in self.work.iter_mut().zip(v) {
                            *w -= coeff * x;
                        }
                    }
                    beta = norm(&self.work);
                    if pass == 0 && beta > 0.5 * initial {
                        break;
                    }
                }
                // Incremental QR with Givens rotations. The subdiagonal
                // entry of the newest column is beta before its rotation.
                for (j, &(c, s)) in rotations[..k].iter().enumerate() {
                    let (x, y) = (h[j][k], h[j + 1][k]);
                    h[j][k] = c * x + s * y;
                    h[j + 1][k] = -s * x + c * y;
                }
                let diag = h[k][k].hypot(beta);
                if !diag.is_finite() || diag == 0. {
                    return Err("singular or non-finite Jacobian in GMRES".into());
                }
                let (c, s) = (h[k][k] / diag, beta / diag);
                rotations[k] = (c, s);
                h[k][k] = diag;
                g[k + 1] = -s * g[k];
                g[k] *= c;
                used = k + 1;
                if g[k + 1].abs() <= target || beta == 0. {
                    break;
                }
            }
            for j in (0..used).rev() {
                g[j] = (g[j] - dot(&h[j][j + 1..used], &g[j + 1..used])) / h[j][j];
                for (v, &q) in step.iter_mut().zip(&self.basis[j]) {
                    *v += g[j] * q;
                }
            }
            // Check the true residual before accepting or restarting.
            a.apply(step, &mut self.work);
            for (w, &b) in self.work.iter_mut().zip(&*rhs) {
                *w = b - *w;
            }
            beta = norm(&self.work);
            if !beta.is_finite() {
                return Err("non-finite GMRES residual".into());
            }
            if beta <= target {
                for x in step {
                    *x *= scale;
                }
                return Ok(());
            }
        }
        Err(format!("GMRES did not converge in {CYCLES} restarts"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restarted_gmres_solves_a_nonsymmetric_operator_and_reuses_workspace() {
        // The first Krylov vectors can only reach one further row per
        // iteration. A single restart-length cycle cannot solve this case.
        let n = RESTART * 3;
        let mut a = Matrix::default();
        a.clear();
        let scales = vec![1.; n];
        for i in 0..n {
            a.add(i, 1.);
            if i > 0 {
                a.add(i - 1, -0.85);
            }
            a.finish_row(&scales, &mut 0.).unwrap();
        }
        let mut g = Gmres::default();
        let mut step = vec![0.; n];
        for input in [1., -1e-22, 1e145] {
            let mut rhs = vec![0.; n];
            rhs[0] = input;
            g.solve(&a, &mut rhs, &mut step).unwrap();
            for (i, &x) in step.iter().enumerate() {
                assert!((x / input - 0.85_f64.powi(i as i32)).abs() < 5e-8);
            }
            assert_eq!(g.basis.len(), RESTART);
        }
    }
}
