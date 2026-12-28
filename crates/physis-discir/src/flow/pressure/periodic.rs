//! The periodic five-point pressure operator is diagonal in the real Fourier
//! basis. A separable Hartley transform avoids a complex field, and applying
//! the same transform twice recovers the input times the number of cells.

use std::f64::consts::{PI, TAU};

use super::{PoissonSolution, norm, solve_with_initial};
use crate::field::Scalar2D;
use crate::grid::Bounds;

pub(in crate::flow) fn solve_periodic(
    rhs: &Scalar2D,
    tolerance: f64,
    max_iterations: usize,
) -> PoissonSolution {
    let grid = rhs.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let count = (nx * ny) as f64;
    let mut b: Vec<f64> = grid
        .iter_cells()
        .map(|(i, j)| rhs.value(i as isize, j as isize))
        .collect();
    let mean = b.iter().sum::<f64>() / count;
    for v in &mut b {
        *v -= mean;
    }
    let mut modes = b.clone();
    let mut scratch = vec![0.0; nx.max(ny)];
    let mut column = vec![0.0; ny];
    let x = Axis::new(nx, grid.dx());
    let y = Axis::new(ny, grid.dy());
    let mut transform = |data: &mut [f64]| {
        for row in data.chunks_exact_mut(nx) {
            x.transform(row, &mut scratch[..nx]);
        }
        for i in 0..nx {
            for j in 0..ny {
                column[j] = data[j * nx + i];
            }
            y.transform(&mut column, &mut scratch[..ny]);
            for j in 0..ny {
                data[j * nx + i] = column[j];
            }
        }
    };
    transform(&mut modes);
    // Drop the null mode (zero-mean pressure), invert -div grad on the
    // remaining modes, and include the inverse transform normalization.
    modes[0] = 0.0;
    for (k, value) in modes.iter_mut().enumerate().skip(1) {
        *value /= count * (x.eigen[k % nx] + y.eigen[k / nx]);
    }
    transform(&mut modes);
    let mut pressure = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        pressure.set_value(i, j, modes[j * nx + i]);
    }
    pressure.set_bounds(Bounds::periodic());

    // Verify against the actual finite-volume operator. Use the same CG
    // refinement and tolerance as the wall solver on ill-conditioned grids.
    let lap = pressure.laplacian();
    let scale = norm(&b).max(f64::MIN_POSITIVE);
    for (i, j) in grid.iter_cells() {
        b[j * nx + i] += lap.value(i as isize, j as isize);
    }
    let residual = norm(&b) / scale;
    if residual > tolerance {
        return solve_with_initial(
            rhs,
            Some(&modes),
            tolerance,
            max_iterations,
            Bounds::periodic(),
            None,
        );
    }
    PoissonSolution {
        pressure,
        iterations: 0,
        residual,
    }
}

struct Axis {
    roots: Vec<(f64, f64)>,
    eigen: Vec<f64>,
}

impl Axis {
    fn new(n: usize, spacing: f64) -> Self {
        Self {
            roots: (0..n)
                .map(|k| (TAU * k as f64 / n as f64).sin_cos())
                .collect(),
            eigen: (0..n)
                .map(|k| (2.0 * (PI * k.min(n - k) as f64 / n as f64).sin() / spacing).powi(2))
                .collect(),
        }
    }

    // H(k) = sum_j x(j) [cos(2πjk/n) + sin(2πjk/n)]. Split even lengths
    // recursively and evaluate odd factors directly (e.g. 3 for a 192 row).
    fn transform(&self, data: &mut [f64], scratch: &mut [f64]) {
        let n = data.len();
        if n == 1 {
            return;
        }
        let stride = self.roots.len() / n;
        if !n.is_multiple_of(2) {
            for (k, out) in scratch.iter_mut().enumerate() {
                *out = data
                    .iter()
                    .enumerate()
                    .map(|(j, v)| {
                        let (s, c) = self.roots[(k * j % n) * stride];
                        v * (s + c)
                    })
                    .sum();
            }
            data.copy_from_slice(scratch);
            return;
        }
        let half = n / 2;
        let (even, odd) = scratch.split_at_mut(half);
        for k in 0..half {
            even[k] = data[2 * k];
            odd[k] = data[2 * k + 1];
        }
        self.transform(even, &mut data[..half]);
        self.transform(odd, &mut data[..half]);
        for k in 0..half {
            let (s, c) = self.roots[stride * k];
            let twiddle = c * odd[k] + s * odd[(half - k) % half];
            data[k] = even[k] + twiddle;
            data[k + half] = even[k] - twiddle;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Grid2D;

    #[test]
    fn direct_periodic_projection_agrees_with_cg_on_rectangles() {
        for (nx, ny) in [(8, 16), (24, 18), (7, 11), (1, 8), (9, 1)] {
            let grid = Grid2D::new(0.0, 0.0, 1.5, 0.8, nx, ny).unwrap();
            let mut rhs = Scalar2D::cell(grid.clone());
            for (i, j) in grid.iter_cells() {
                rhs.set_value(i, j, 1.0 + ((3 * i + 7 * j + 5 * i * j) as f64).sin());
            }
            let direct = solve_periodic(&rhs, 1e-11, 0);
            let cg = solve_with_initial(&rhs, None, 1e-11, 1000, Bounds::periodic(), None);
            assert!(direct.residual < 1e-11 && cg.residual < 1e-11);
            assert!(direct.pressure.volume_integral().abs() < 1e-13);
            assert!(direct.pressure.plus_scaled(-1.0, &cg.pressure).max_abs() < 1e-11);
        }
    }
}
