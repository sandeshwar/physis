//! Numerical gradient estimation and unconstrained BFGS minimisation.
//!
//! The gradient is estimated by central differences. The minimiser is
//! classical BFGS with an inverse-Hessian approximation, a backtracking
//! Armijo line search, and a curvature safeguard that skips updates with
//! non-positive s^T y.

/// Estimates the gradient of f at x by central differences with a
/// per-coordinate step h_i = 1e-6 * max(1, |x_i|).
#[must_use]
pub fn numerical_gradient<F: Fn(&[f64]) -> f64>(f: &F, x: &[f64]) -> Vec<f64> {
    let mut gradient = vec![0.0; x.len()];
    let mut x_plus = x.to_vec();
    let mut x_minus = x.to_vec();
    for i in 0..x.len() {
        let h = 1e-6 * 1.0_f64.max(x[i].abs());
        x_plus[i] = x[i] + h;
        x_minus[i] = x[i] - h;
        gradient[i] = (f(&x_plus) - f(&x_minus)) / (2.0 * h);
        x_plus[i] = x[i];
        x_minus[i] = x[i];
    }
    gradient
}

/// Result of a BFGS minimisation run.
#[derive(Debug, Clone, PartialEq)]
pub struct OptResult {
    /// Best point found.
    pub x: Vec<f64>,
    /// Function value at 'x'.
    pub f: f64,
    /// Number of accepted BFGS steps taken.
    pub iterations: usize,
    /// True when the infinity norm of the gradient fell below the
    /// requested tolerance.
    pub converged: bool,
}

/// Minimises f starting from x0 with the BFGS method.
///
/// Gradients are central finite differences (see 'numerical_gradient').
/// Each step uses the inverse-Hessian approximation H (initially the
/// identity): the direction p = -H g must be a descent direction, a
/// backtracking Armijo line search (sufficient-decrease constant 1e-4,
/// halving) chooses the step length, and the BFGS inverse-Hessian update
/// is skipped whenever the curvature condition s^T y > 0 fails. Iteration
/// stops when the infinity norm of the gradient is below tol, when the
/// line search cannot find an acceptable step after resetting H to the
/// identity, or when max_iter steps have been taken.
#[must_use]
pub fn bfgs<F: Fn(&[f64]) -> f64>(f: &F, x0: &[f64], tol: f64, max_iter: usize) -> OptResult {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    if n == 0 {
        return OptResult {
            x,
            f: fx,
            iterations: 0,
            converged: true,
        };
    }

    let mut h_inv = identity(n);
    let mut gradient = numerical_gradient(f, &x);
    let mut iterations = 0_usize;

    while iterations < max_iter {
        if gradient_inf_norm(&gradient) < tol {
            return OptResult {
                x,
                f: fx,
                iterations,
                converged: true,
            };
        }

        let mut direction = mat_vec(&h_inv, &gradient)
            .iter()
            .map(|value| -value)
            .collect::<Vec<f64>>();
        // Descent safeguard: a non-descent direction means H has lost
        // positive definiteness, so restart from steepest descent.
        if dot(&gradient, &direction) >= 0.0 {
            h_inv = identity(n);
            direction = gradient.iter().map(|value| -value).collect();
        }
        let slope = dot(&gradient, &direction);

        // Backtracking Armijo line search.
        let mut alpha = 1.0_f64;
        let mut accepted: Option<(Vec<f64>, f64)> = None;
        for _ in 0..60 {
            let candidate: Vec<f64> = x
                .iter()
                .zip(direction.iter())
                .map(|(xi, pi)| xi + alpha * pi)
                .collect();
            let f_candidate = f(&candidate);
            if f_candidate.is_finite() && f_candidate <= fx + 1e-4 * alpha * slope {
                accepted = Some((candidate, f_candidate));
                break;
            }
            alpha *= 0.5;
        }
        let Some((x_new, f_new)) = accepted else {
            // No acceptable step along this direction. One reset to the
            // identity may recover a usable direction; otherwise stop.
            if is_identity(&h_inv) {
                break;
            }
            h_inv = identity(n);
            continue;
        };

        let step: Vec<f64> = x_new.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let gradient_new = numerical_gradient(f, &x_new);
        let y: Vec<f64> = gradient_new
            .iter()
            .zip(gradient.iter())
            .map(|(a, b)| a - b)
            .collect();

        // BFGS inverse-Hessian update, safeguarded by s^T y > 0.
        let curvature = dot(&step, &y);
        if curvature > 0.0 {
            h_inv = bfgs_inverse_update(&h_inv, &step, &y, curvature);
        }

        x = x_new;
        fx = f_new;
        gradient = gradient_new;
        iterations += 1;
    }

    OptResult {
        x,
        f: fx,
        iterations,
        converged: gradient_inf_norm(&gradient) < tol,
    }
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; n]; n];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    matrix
}

fn is_identity(matrix: &[Vec<f64>]) -> bool {
    matrix.iter().enumerate().all(|(i, row)| {
        row.iter()
            .enumerate()
            .all(|(j, value)| value == if i == j { &1.0 } else { &0.0 })
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn gradient_inf_norm(gradient: &[f64]) -> f64 {
    gradient
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

fn mat_vec(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vector.iter()).map(|(a, b)| a * b).sum())
        .collect()
}

/// H_new = (I - rho s y^T) H (I - rho y s^T) + rho s s^T, rho = 1 / (s^T y).
fn bfgs_inverse_update(h_inv: &[Vec<f64>], s: &[f64], y: &[f64], curvature: f64) -> Vec<Vec<f64>> {
    let n = s.len();
    let rho = 1.0 / curvature;
    // A = (I - rho s y^T) H
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut value = h_inv[i][j];
            for k in 0..n {
                value -= rho * s[i] * y[k] * h_inv[k][j];
            }
            a[i][j] = value;
        }
    }
    // H_new = A (I - rho y s^T) + rho s s^T
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut value = a[i][j];
            for k in 0..n {
                value -= rho * a[i][k] * y[k] * s[j];
            }
            out[i][j] = value + rho * s[i] * s[j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{bfgs, numerical_gradient};

    fn quadratic(x: &[f64]) -> f64 {
        (x[0] - 1.0) * (x[0] - 1.0) + 2.0 * (x[1] + 2.0) * (x[1] + 2.0)
    }

    fn rosenbrock(x: &[f64]) -> f64 {
        (1.0 - x[0]) * (1.0 - x[0]) + 100.0 * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0])
    }

    #[test]
    fn gradient_of_quadratic_matches_analytic() {
        let point = [0.5, 0.3];
        let gradient = numerical_gradient(&quadratic, &point);
        // d/dx = 2(x-1), d/dy = 4(y+2).
        assert!((gradient[0] - 2.0 * (point[0] - 1.0)).abs() < 1e-7);
        assert!((gradient[1] - 4.0 * (point[1] + 2.0)).abs() < 1e-7);
    }

    #[test]
    fn bfgs_minimises_quadratic() {
        let result = bfgs(&quadratic, &[0.0, 0.0], 1e-10, 100);
        assert!(result.converged, "result: {result:?}");
        assert!((result.x[0] - 1.0).abs() < 1e-6, "x: {:?}", result.x);
        assert!((result.x[1] + 2.0).abs() < 1e-6, "x: {:?}", result.x);
        assert!(result.f < 1e-12, "f: {}", result.f);
    }

    #[test]
    fn bfgs_minimises_rosenbrock() {
        let result = bfgs(&rosenbrock, &[-1.2, 1.0], 1e-10, 500);
        assert!(result.f < 1e-8, "f: {} result: {result:?}", result.f);
        assert!(
            (result.x[0] - 1.0).abs() < 1e-3,
            "x should be near 1: {:?}",
            result.x
        );
        assert!(
            (result.x[1] - 1.0).abs() < 1e-3,
            "y should be near 1: {:?}",
            result.x
        );
    }
}
