//! Matrix-free conjugate gradients for the symmetric systems this crate builds.
//!
//! Both the periodic cell problems and the steady diffusion solves reduce to a
//! symmetric positive (semi-)definite operator applied to a grid field. The
//! operators are never assembled: [`cg`] takes the stencil as a closure and is
//! fed a Jacobi diagonal when one is cheap to build.

/// Outcome of a conjugate-gradient solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgReport {
    /// Matrix-vector products performed.
    pub iterations: usize,
    /// Final residual in the 2-norm of the preconditioned system.
    pub residual: f64,
    /// Whether `residual` fell below the requested tolerance.
    pub converged: bool,
}

/// Solves `A x = b` with Jacobi-preconditioned conjugate gradients.
///
/// `apply` computes `y = A x` for a supplied `x`; `diag` is a positive
/// approximation of the diagonal of `A`. The iteration starts from zero and
/// returns `(x, report)`. It does not panic on stagnation: a non-converged
/// report is returned so the caller can decide whether that is a bug.
pub fn cg<A>(
    n: usize,
    mut apply: A,
    diag: &[f64],
    b: &[f64],
    tol: f64,
    max_iter: usize,
) -> (Vec<f64>, CgReport)
where
    A: FnMut(&[f64], &mut [f64]),
{
    assert_eq!(b.len(), n, "right-hand side length");
    assert_eq!(diag.len(), n, "diagonal length");

    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    // z = M^-1 r
    let mut z: Vec<f64> = r
        .iter()
        .zip(diag)
        .map(|(ri, di)| ri / di.max(f64::MIN_POSITIVE))
        .collect();
    let mut p = z.clone();
    let mut ap = vec![0.0; n];
    let mut rho = dot(&r, &z);
    let rhs = norm2(b).max(f64::MIN_POSITIVE);

    let mut residual = norm2(&r) / rhs;
    if residual <= tol {
        return (
            x,
            CgReport {
                iterations: 0,
                residual,
                converged: true,
            },
        );
    }

    let mut iterations = max_iter;
    for iteration in 1..=max_iter {
        apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap <= 0.0 || !pap.is_finite() {
            iterations = iteration;
            break;
        }
        let alpha = rho / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        residual = norm2(&r) / rhs;
        if residual <= tol {
            return (
                x,
                CgReport {
                    iterations: iteration,
                    residual,
                    converged: true,
                },
            );
        }
        if !residual.is_finite() {
            iterations = iteration;
            break;
        }
        for i in 0..n {
            z[i] = r[i] / diag[i].max(f64::MIN_POSITIVE);
        }
        let rho_new = dot(&r, &z);
        if rho == 0.0 || !rho.is_finite() || !rho_new.is_finite() {
            iterations = iteration;
            break;
        }
        let beta = rho_new / rho;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rho = rho_new;
    }

    (
        x,
        CgReport {
            iterations,
            residual,
            converged: false,
        },
    )
}

/// Removes the mean from a field in place.
pub fn project_zero_mean(values: &mut [f64]) {
    if values.is_empty() {
        return;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for v in values.iter_mut() {
        *v -= mean;
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
