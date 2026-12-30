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
//! incomplete Cholesky factorisation `M = L D⁻¹ Lᵀ` of the five-point stencil
//! (IC(0)), which keeps the iteration count near `sqrt(n)` instead of `n` and
//! lets the residual reach the `1e-12` range the divergence audit needs.
//! Closed and periodic domains give `A` a constant null space, so the
//! right-hand side is projected to zero mean and the gauge is fixed to zero
//! mean after the solve.
//!
//! The operator is applied with an allocation-free five-point stencil on flat
//! row-major storage, identical to `Scalar2D::laplacian` with the pressure
//! boundary conditions applied.

use crate::field::Scalar2D;
use crate::grid::{Bc, Bounds, Region};
use crate::kahan::KahanSum;

mod periodic;
pub(super) use periodic::solve_periodic;

/// Iterations between exact-residual restarts of the conjugate-gradient loop.
const RESTART_INTERVAL: usize = 256;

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

/// Solves `-L φ = rhs` starting from `initial` (the previous step's potential),
/// which removes most of the conjugate-gradient work in successive steps.
///
/// `solid` marks the immersed body: its cells are not unknowns, the faces that
/// touch it carry zero velocity, and the potential is not differentiated
/// there, so the corrected velocity is divergence-free *and* no-slip in one
/// projection.
pub(crate) fn solve_with_initial(
    rhs: &Scalar2D,
    initial: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
    bounds: Bounds,
    solid: Option<&Region>,
) -> PoissonSolution {
    let grid = rhs.grid().clone();
    let (nx, ny) = (grid.nx(), grid.ny());
    let (dx, dy) = (grid.dx(), grid.dy());
    let count = nx * ny;
    let (inv_dx2, inv_dy2) = (1.0 / (dx * dx), 1.0 / (dy * dy));
    let wrap_x = bounds.left == Bc::Periodic && bounds.right == Bc::Periodic;
    let wrap_y = bounds.bottom == Bc::Periodic && bounds.top == Bc::Periodic;

    let index = |i: usize, j: usize| j * nx + i;
    let is_fluid = |i: usize, j: usize| solid.is_none_or(|region| !region.contains(i, j));

    // Five-point stencil with the body faces removed: a face touching a solid
    // cell is a wall (zero velocity), so it contributes nothing to the cell's
    // divergence or to its potential equation.
    let mut diagonal = vec![0.0; count];
    let mut links: Vec<[(usize, f64); 4]> = vec![[(0, 0.0); 4]; count];
    let mut boundary_rhs = vec![0.0; count];
    for j in 0..ny {
        for i in 0..nx {
            let idx = index(i, j);
            if !is_fluid(i, j) {
                diagonal[idx] = 1.0;
                continue;
            }
            let mut sum = 0.0;
            let mut west = (0usize, 0.0f64);
            let mut east = (0usize, 0.0f64);
            let mut south = (0usize, 0.0f64);
            let mut north = (0usize, 0.0f64);
            if i > 0 && is_fluid(i - 1, j) {
                west = (index(i - 1, j), inv_dx2);
                sum += inv_dx2;
            } else if i == 0 && wrap_x && is_fluid(nx - 1, j) {
                west = (index(nx - 1, j), inv_dx2);
                sum += inv_dx2;
            } else if i == 0
                && !wrap_x
                && let Bc::Dirichlet(value) = bounds.left
            {
                sum += 2.0 * inv_dx2;
                boundary_rhs[idx] += 2.0 * value * inv_dx2;
            }
            if i + 1 < nx && is_fluid(i + 1, j) {
                east = (index(i + 1, j), inv_dx2);
                sum += inv_dx2;
            } else if i + 1 == nx && wrap_x && is_fluid(0, j) {
                east = (index(0, j), inv_dx2);
                sum += inv_dx2;
            } else if i + 1 == nx
                && !wrap_x
                && let Bc::Dirichlet(value) = bounds.right
            {
                sum += 2.0 * inv_dx2;
                boundary_rhs[idx] += 2.0 * value * inv_dx2;
            }
            if j > 0 && is_fluid(i, j - 1) {
                south = (index(i, j - 1), inv_dy2);
                sum += inv_dy2;
            } else if j == 0 && wrap_y && is_fluid(i, ny - 1) {
                south = (index(i, ny - 1), inv_dy2);
                sum += inv_dy2;
            } else if j == 0
                && !wrap_y
                && let Bc::Dirichlet(value) = bounds.bottom
            {
                sum += 2.0 * inv_dy2;
                boundary_rhs[idx] += 2.0 * value * inv_dy2;
            }
            if j + 1 < ny && is_fluid(i, j + 1) {
                north = (index(i, j + 1), inv_dy2);
                sum += inv_dy2;
            } else if j + 1 == ny && wrap_y && is_fluid(i, 0) {
                north = (index(i, 0), inv_dy2);
                sum += inv_dy2;
            } else if j + 1 == ny
                && !wrap_y
                && let Bc::Dirichlet(value) = bounds.top
            {
                sum += 2.0 * inv_dy2;
                boundary_rhs[idx] += 2.0 * value * inv_dy2;
            }
            links[idx] = [west, east, south, north];
            diagonal[idx] = sum;
        }
    }
    let apply = |input: &[f64], out: &mut [f64]| {
        for k in 0..count {
            let mut value = diagonal[k] * input[k];
            for &(neighbour, weight) in &links[k] {
                if weight != 0.0 {
                    value -= weight * input[neighbour];
                }
            }
            out[k] = value;
        }
    };

    let has_dirichlet = [bounds.left, bounds.right, bounds.bottom, bounds.top]
        .iter()
        .any(|bc| matches!(bc, Bc::Dirichlet(_)));

    let mut fluid_count = 0usize;
    let mut sum = KahanSum::new();
    for j in 0..ny {
        for i in 0..nx {
            if is_fluid(i, j) {
                sum.add(rhs.value(i as isize, j as isize));
                fluid_count += 1;
            }
        }
    }
    // A Dirichlet pressure boundary anchors the gauge and makes the operator
    // nonsingular; subtracting the mean would corrupt that boundary value.
    let mean = if has_dirichlet || fluid_count == 0 {
        0.0
    } else {
        sum.value() / fluid_count as f64
    };
    let mut b = vec![0.0; count];
    for j in 0..ny {
        for i in 0..nx {
            if is_fluid(i, j) {
                let idx = index(i, j);
                b[idx] = rhs.value(i as isize, j as isize) + boundary_rhs[idx] - mean;
            }
        }
    }

    let mut x = vec![0.0; count];
    if let Some(guess) = initial.filter(|guess| guess.len() == count) {
        let guess_mean = if has_dirichlet || fluid_count == 0 {
            0.0
        } else {
            let mut total = 0.0;
            for j in 0..ny {
                for i in 0..nx {
                    if is_fluid(i, j) {
                        total += guess[index(i, j)];
                    }
                }
            }
            total / fluid_count as f64
        };
        for j in 0..ny {
            for i in 0..nx {
                if is_fluid(i, j) {
                    let idx = index(i, j);
                    x[idx] = guess[idx] - guess_mean;
                }
            }
        }
    }

    // IC(0) factor of the masked five-point stencil: the pivots use only the
    // west and south links, which are already computed in row-major order.
    let mut factor = vec![0.0; count];
    for idx in 0..count {
        if diagonal[idx] == 0.0 {
            continue;
        }
        let mut pivot = diagonal[idx];
        for &(neighbour, weight) in &links[idx] {
            if weight != 0.0 && neighbour < idx && factor[neighbour] > 0.0 {
                pivot -= weight * weight / factor[neighbour];
            }
        }
        factor[idx] = pivot.max(f64::MIN_POSITIVE);
    }
    let mut work = vec![0.0; count];
    let precondition = |r: &[f64], out: &mut [f64], work: &mut [f64]| {
        for idx in 0..count {
            if factor[idx] == 0.0 {
                work[idx] = 0.0;
                continue;
            }
            let mut value = r[idx];
            for &(neighbour, weight) in &links[idx] {
                if weight != 0.0 && neighbour < idx {
                    value += weight * work[neighbour];
                }
            }
            work[idx] = value / factor[idx];
        }
        for idx in (0..count).rev() {
            if factor[idx] == 0.0 {
                out[idx] = 0.0;
                continue;
            }
            let mut value = factor[idx] * work[idx];
            for &(neighbour, weight) in &links[idx] {
                if weight != 0.0 && neighbour > idx {
                    value += weight * out[neighbour];
                }
            }
            out[idx] = value / factor[idx];
        }
    };

    let mut ap = vec![0.0; count];
    apply(&x, &mut ap);
    let mut r: Vec<f64> = b.iter().zip(&ap).map(|(b, ap)| b - ap).collect();
    let b_norm = norm(&b).max(f64::MIN_POSITIVE);
    let mut residual = norm(&r) / b_norm;
    // A rapid change in body motion or forcing can make the previous
    // pressure a worse guess than zero. Avoid subtracting a much larger
    // potential to recover a tiny correction in a singular system.
    if residual > 1.0 {
        x.fill(0.);
        r.copy_from_slice(&b);
        residual = norm(&r) / b_norm;
    }
    let mut z = vec![0.0; count];
    precondition(&r, &mut z, &mut work);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);

    let mut iterations = 0;

    let mut since_restart = 0usize;
    while residual.is_finite() && residual > tolerance && iterations < max_iterations {
        if !rz.is_finite() || rz == 0.0 {
            break;
        }
        apply(&p, &mut ap);
        let curvature = dot(&p, &ap);
        // Loss of conjugacy shows up as a non-positive curvature; rebuild the
        // exact residual from `b - A x` instead of trusting the recursively
        // updated one, which is what limits plain CG below about `1e-10`.
        if !curvature.is_finite() || curvature <= 0.0 || since_restart >= RESTART_INTERVAL {
            let non_positive = !curvature.is_finite() || curvature <= 0.0;
            if non_positive && since_restart == 0 {
                break;
            }
            apply(&x, &mut ap);
            for k in 0..count {
                r[k] = b[k] - ap[k];
            }
            precondition(&r, &mut z, &mut work);
            p.copy_from_slice(&z);
            rz = dot(&r, &z);
            residual = norm(&r) / b_norm;
            since_restart = 0;
            iterations += 1;
            if !curvature.is_finite() || !rz.is_finite() || rz == 0.0 {
                break;
            }
            continue;
        }
        let alpha = rz / curvature;
        for k in 0..count {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        iterations += 1;
        since_restart += 1;
        residual = norm(&r) / b_norm;
        if !residual.is_finite() {
            break;
        }
        if residual <= tolerance {
            // The recursively updated residual can drift below the true one;
            // confirm with `b - A x` before accepting the projection.
            apply(&x, &mut ap);
            residual = exact_residual(&b, &ap) / b_norm;
            if !residual.is_finite() || residual <= tolerance {
                break;
            }
            for k in 0..count {
                r[k] = b[k] - ap[k];
            }
            precondition(&r, &mut z, &mut work);
            p.copy_from_slice(&z);
            rz = dot(&r, &z);
            since_restart = 0;
            continue;
        }
        precondition(&r, &mut z, &mut work);
        let rz_next = dot(&r, &z);
        if !rz_next.is_finite() || rz_next == 0.0 {
            break;
        }
        let beta = rz_next / rz;
        for k in 0..count {
            p[k] = z[k] + beta * p[k];
        }
        rz = rz_next;
    }

    let mut gauge = 0.0;
    if !has_dirichlet {
        for j in 0..ny {
            for i in 0..nx {
                if is_fluid(i, j) {
                    gauge += x[index(i, j)];
                }
            }
        }
        gauge = if fluid_count == 0 {
            0.0
        } else {
            gauge / fluid_count as f64
        };
    }
    let mut pressure = Scalar2D::cell(grid);
    pressure.set_bounds(bounds);
    for j in 0..ny {
        for i in 0..nx {
            if is_fluid(i, j) {
                pressure.set_value(i, j, x[index(i, j)] - gauge);
            }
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

fn exact_residual(b: &[f64], ax: &[f64]) -> f64 {
    let mut sum = KahanSum::new();
    for (b, ax) in b.iter().zip(ax) {
        let difference = b - ax;
        sum.add(difference * difference);
    }
    sum.value().max(0.0).sqrt()
}
