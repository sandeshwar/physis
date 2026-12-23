//! Pressure projection: a matrix-free conjugate-gradient solve of the Poisson
//! equation for the kinematic pressure.
//!
//! Chorin splitting adds the pressure gradient that removes the divergence of
//! the predictor velocity. With `φ = p / ρ₀` and the discrete cell Laplacian
//! `L = div(grad)` (negative definite), the correction
//!
//! ```text
//! u ← u* - dt grad φ,    -L φ = (1/dt) div u*
//! ```
//!
//! leaves `div u = 0`. We solve the symmetric positive-definite system
//! `A φ = b` with `A = -L` using conjugate gradients preconditioned by the
//! constant Jacobi diagonal of the five-point stencil. Closed and periodic
//! domains give `A` a constant null space, so the right-hand side is projected
//! to zero mean and the gauge is fixed to zero mean after the solve.
//!
//! The operator is applied with an allocation-free five-point stencil on flat
//! row-major storage, identical to `Scalar2D::laplacian` with the pressure
//! boundary conditions applied.

use crate::field::Scalar2D;
use crate::grid::{Bc, Bounds, Grid2D};
use crate::kahan::KahanSum;

/// A completed Poisson solve.
#[derive(Clone, Debug)]
pub(crate) struct PoissonSolution {
    /// Kinematic pressure `φ` with zero mean.
    pub pressure: Scalar2D,
    /// Conjugate-gradient iterations taken.
    pub iterations: usize,
    /// Final relative residual `||r|| / ||b||`.
    pub residual: f64,
}

/// Solves `-L φ = rhs` on the interior, preconditioned by the Jacobi diagonal.
pub(crate) fn solve(
    rhs: &Scalar2D,
    tolerance: f64,
    max_iterations: usize,
    bounds: Bounds,
) -> PoissonSolution {
    let grid = rhs.grid().clone();
    let (nx, ny) = (grid.nx(), grid.ny());
    let (dx, dy) = (grid.dx(), grid.dy());
    let count = nx * ny;
    let diagonal_inverse = 1.0 / (2.0 * (1.0 / (dx * dx) + 1.0 / (dy * dy)));
    let wrap_x = bounds.left == Bc::Periodic && bounds.right == Bc::Periodic;
    let wrap_y = bounds.bottom == Bc::Periodic && bounds.top == Bc::Periodic;

    let index = |i: usize, j: usize| j * nx + i;
    let resolve = |i: isize, j: isize| -> (usize, usize) {
        let ii = if wrap_x {
            i.rem_euclid(nx as isize) as usize
        } else {
            i.clamp(0, nx as isize - 1) as usize
        };
        let jj = if wrap_y {
            j.rem_euclid(ny as isize) as usize
        } else {
            j.clamp(0, ny as isize - 1) as usize
        };
        (ii, jj)
    };
    let sample = |field: &[f64], i: isize, j: isize| -> f64 {
        let (ii, jj) = resolve(i, j);
        field[index(ii, jj)]
    };

    let mean = mean(rhs, &grid);
    let mut b = vec![0.0; count];
    for j in 0..ny {
        for i in 0..nx {
            b[index(i, j)] = rhs.value(i as isize, j as isize) - mean;
        }
    }

    let mut x = vec![0.0; count];
    let mut r = b.clone();
    let mut z: Vec<f64> = r.iter().map(|value| diagonal_inverse * value).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let b_norm = norm(&b).max(f64::MIN_POSITIVE);
    let mut ap = vec![0.0; count];

    let mut iterations = 0;
    let mut residual = norm(&r) / b_norm;
    while residual > tolerance && iterations < max_iterations {
        for j in 0..ny {
            for i in 0..nx {
                let centre = p[index(i, j)];
                let (ii, jj) = (i as isize, j as isize);
                let lap_x =
                    (sample(&p, ii + 1, jj) - 2.0 * centre + sample(&p, ii - 1, jj)) / (dx * dx);
                let lap_y =
                    (sample(&p, ii, jj + 1) - 2.0 * centre + sample(&p, ii, jj - 1)) / (dy * dy);
                ap[index(i, j)] = -(lap_x + lap_y);
            }
        }
        let curvature = dot(&p, &ap);
        if curvature <= 0.0 {
            break;
        }
        let alpha = rz / curvature;
        for k in 0..count {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        iterations += 1;
        residual = norm(&r) / b_norm;
        if residual <= tolerance {
            break;
        }
        for k in 0..count {
            z[k] = diagonal_inverse * r[k];
        }
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        for k in 0..count {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_next;
    }

    let gauge = x.iter().sum::<f64>() / count as f64;
    let mut pressure = Scalar2D::cell(grid);
    pressure.set_bounds(bounds);
    for j in 0..ny {
        for i in 0..nx {
            pressure.set_value(i, j, x[index(i, j)] - gauge);
        }
    }

    PoissonSolution {
        pressure,
        iterations,
        residual,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = KahanSum::new();
    for (x, y) in a.iter().zip(b) {
        sum.add(x * y);
    }
    sum.value()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).max(0.0).sqrt()
}

fn mean(a: &Scalar2D, grid: &Grid2D) -> f64 {
    let mut sum = KahanSum::new();
    for (i, j) in grid.iter_cells() {
        sum.add(a.value(i as isize, j as isize));
    }
    sum.value() / grid.cell_count() as f64
}
