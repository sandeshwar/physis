//! One-dimensional discontinuous Galerkin method for linear advection.
//!
//! The equation is `u_t + a * u_x = 0` with a positive wave speed `a` on a
//! periodic domain `[0, L]`. The domain is split into uniform elements of
//! width `h = L / n_elements`. On every element the solution is represented
//! nodally on the `Legendre-Gauss-Lobatto` (`LGL`) points (endpoints plus
//! the interior roots of the derivative of the Legendre polynomial of the
//! element degree). Degrees `1` through `4` are supported; the `LGL` nodes
//! and weights are computed numerically (Newton iteration on Legendre
//! polynomials) rather than tabulated.
//!
//! Time integration uses the classical explicit `RK4` method. The step
//! size follows a `CFL` restriction with the element degree squared in the
//! denominator,
//!
//! ```text
//! dt = CFL * h / (a * degree^2),   CFL = 0.1.
//! ```
//!
//! The semi-discrete scheme is the nodal weak form with a diagonal
//! (lumped) mass matrix from `LGL` quadrature and an upwind numerical flux
//! `a * u_upwind` at every interface; periodicity wraps the flux at the
//! domain ends. For degree `p` and a smooth solution the `L2` error is
//! `O(h^(p+1))` (with `RK4` contributing an `O(dt^4)` term).

use std::f64::consts::PI;
use std::fmt;

/// CFL number used for the explicit time step,
/// `dt = CFL * h / (speed * degree^2)`.
pub const CFL: f64 = 0.1;

/// Error returned by [`Dg1d`] construction and helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DgError {
    /// An input (element count, degree, domain length or wave speed) is
    /// outside the supported range; the payload describes the problem.
    InvalidInput(String),
}

impl fmt::Display for DgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DgError::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for DgError {}

/// Evaluate the Legendre polynomial `P_n(x)` and its derivative `P_n'(x)`
/// by the three-term recurrence and its differentiated form.
fn legendre_and_derivative(degree: usize, x: f64) -> (f64, f64) {
    if degree == 0 {
        return (1.0, 0.0);
    }
    let mut p_prev = 1.0;
    let mut dp_prev = 0.0;
    let mut p_curr = x;
    let mut dp_curr = 1.0;
    if degree == 1 {
        return (p_curr, dp_curr);
    }
    for k in 1..degree {
        let kf = k as f64;
        let p_next = ((2.0 * kf + 1.0) * x * p_curr - kf * p_prev) / (kf + 1.0);
        let dp_next = ((2.0 * kf + 1.0) * (p_curr + x * dp_curr) - kf * dp_prev) / (kf + 1.0);
        p_prev = p_curr;
        dp_prev = dp_curr;
        p_curr = p_next;
        dp_curr = dp_next;
    }
    (p_curr, dp_curr)
}

/// Compute the `LGL` nodes and quadrature weights on `[-1, 1]` for the
/// given polynomial degree.
///
/// The endpoints are `-1` and `1`; each interior node is a root of
/// `P_degree'(x)`, found by Newton iteration seeded with
/// `-cos(pi * i / degree)` and using
/// `(1 - x^2) P'' = 2 x P' - degree (degree + 1) P`. Weights use the
/// standard formula `w_i = 2 / (degree (degree + 1) [P_degree(x_i)]^2)`.
fn lgl_nodes_weights(degree: usize) -> (Vec<f64>, Vec<f64>) {
    let n = degree + 1;
    let mut nodes = vec![0.0; n];
    nodes[0] = -1.0;
    nodes[degree] = 1.0;
    let p_f = degree as f64;
    for (offset, node) in nodes[1..degree].iter_mut().enumerate() {
        let i = offset + 1;
        let mut x = -(PI * i as f64 / p_f).cos();
        for _ in 0..100 {
            let (p_val, p_deriv) = legendre_and_derivative(degree, x);
            let p_second = (2.0 * x * p_deriv - p_f * (p_f + 1.0) * p_val) / (1.0 - x * x);
            let delta = p_deriv / p_second;
            x -= delta;
            if delta.abs() < 1e-15 {
                break;
            }
        }
        *node = x;
    }
    let scale = 2.0 / (p_f * (p_f + 1.0));
    let weights = nodes
        .iter()
        .map(|&x| {
            let (p_val, _) = legendre_and_derivative(degree, x);
            scale / (p_val * p_val)
        })
        .collect();
    (nodes, weights)
}

/// Differentiation matrix `D[i][j] = l_j'(x_i)` for the Lagrange basis on
/// `nodes`, via barycentric weights; the diagonal is the negative row sum
/// so constant states differentiate to exactly zero.
fn differentiation_matrix(nodes: &[f64]) -> Vec<f64> {
    let n = nodes.len();
    let mut beta = vec![0.0; n];
    for j in 0..n {
        let mut prod = 1.0;
        for k in 0..n {
            if k != j {
                prod *= nodes[j] - nodes[k];
            }
        }
        beta[j] = 1.0 / prod;
    }
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        let mut row_sum = 0.0;
        for j in 0..n {
            if i != j {
                let value = (beta[j] / beta[i]) / (nodes[i] - nodes[j]);
                d[i * n + j] = value;
                row_sum += value;
            }
        }
        d[i * n + i] = -row_sum;
    }
    d
}

/// One-dimensional discontinuous Galerkin solver for
/// `u_t + a * u_x = 0` with `a > 0` on the periodic domain `[0, L]`.
///
/// The solution is stored element-major: `solution()[e * nodes + i]` is
/// the value at node `i` of element `e`, where `nodes = degree + 1`.
#[derive(Debug, Clone)]
pub struct Dg1d {
    n_elements: usize,
    degree: usize,
    length: f64,
    speed: f64,
    h: f64,
    dt: f64,
    time: f64,
    nodes_ref: Vec<f64>,
    weights_ref: Vec<f64>,
    diff_matrix: Vec<f64>,
    solution: Vec<f64>,
}

impl Dg1d {
    /// Create a solver with `n_elements` uniform elements on `[0, length]`,
    /// polynomial `degree` in `1..=4`, and positive wave `speed` (the `a`
    /// in `u_t + a * u_x = 0`).
    ///
    /// The solution starts at zero; call [`Dg1d::set_initial`] next. The
    /// time step is `dt = CFL * h / (speed * degree^2)`.
    pub fn new(n_elements: usize, degree: usize, length: f64, speed: f64) -> Result<Self, DgError> {
        if n_elements == 0 {
            return Err(DgError::InvalidInput(
                "n_elements must be at least 1".to_string(),
            ));
        }
        if !(1..=4).contains(&degree) {
            return Err(DgError::InvalidInput(format!(
                "degree must be between 1 and 4, got {degree}"
            )));
        }
        if !length.is_finite() || length <= 0.0 {
            return Err(DgError::InvalidInput(format!(
                "domain length must be positive and finite, got {length}"
            )));
        }
        if !speed.is_finite() || speed <= 0.0 {
            return Err(DgError::InvalidInput(format!(
                "wave speed must be positive and finite, got {speed}"
            )));
        }
        let (nodes_ref, weights_ref) = lgl_nodes_weights(degree);
        let diff_matrix = differentiation_matrix(&nodes_ref);
        let h = length / n_elements as f64;
        let degree_f = degree as f64;
        let dt = CFL * h / (speed * degree_f * degree_f);
        let n_nodes = nodes_ref.len();
        Ok(Self {
            n_elements,
            degree,
            length,
            speed,
            h,
            dt,
            time: 0.0,
            nodes_ref,
            weights_ref,
            diff_matrix,
            solution: vec![0.0; n_elements * n_nodes],
        })
    }

    /// Number of uniform elements.
    pub fn n_elements(&self) -> usize {
        self.n_elements
    }

    /// Polynomial degree per element (also the number of `LGL` intervals).
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Number of nodal values per element, `degree + 1`.
    pub fn nodes_per_element(&self) -> usize {
        self.nodes_ref.len()
    }

    /// Domain length `L`; the domain is `[0, L]`.
    pub fn domain_length(&self) -> f64 {
        self.length
    }

    /// Domain length `L` (alias for [`Dg1d::domain_length`]).
    pub fn length(&self) -> f64 {
        self.length
    }

    /// Wave speed `a` (positive).
    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// Wave speed `a` (alias for [`Dg1d::speed`]).
    pub fn wave_speed(&self) -> f64 {
        self.speed
    }

    /// Element width `h = L / n_elements`.
    pub fn element_width(&self) -> f64 {
        self.h
    }

    /// Element width `h` (alias for [`Dg1d::element_width`]).
    pub fn h(&self) -> f64 {
        self.h
    }

    /// Fixed `RK4` time step, `CFL * h / (speed * degree^2)`.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Fixed time step (alias for [`Dg1d::dt`]).
    pub fn time_step(&self) -> f64 {
        self.dt
    }

    /// Current simulation time.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Reference-element `LGL` nodes on `[-1, 1]`, in increasing order.
    pub fn lgl_nodes(&self) -> &[f64] {
        &self.nodes_ref
    }

    /// Reference-element `LGL` quadrature weights on `[-1, 1]`
    /// (they sum to `2`).
    pub fn lgl_weights(&self) -> &[f64] {
        &self.weights_ref
    }

    /// Physical coordinate of node `i` in element `e`.
    fn node_x(&self, element: usize, i: usize) -> f64 {
        element as f64 * self.h + 0.5 * self.h * (self.nodes_ref[i] + 1.0)
    }

    /// Physical coordinates of the nodes of `element`, in increasing
    /// order.
    ///
    /// # Panics
    ///
    /// Panics if `element >= n_elements()`; use
    /// [`Dg1d::try_element_node_coordinates`] for a checked variant.
    pub fn element_node_coordinates(&self, element: usize) -> Vec<f64> {
        assert!(
            element < self.n_elements,
            "element index {element} out of range for {} elements",
            self.n_elements
        );
        (0..self.nodes_per_element())
            .map(|i| self.node_x(element, i))
            .collect()
    }

    /// Checked variant of [`Dg1d::element_node_coordinates`].
    pub fn try_element_node_coordinates(&self, element: usize) -> Result<Vec<f64>, DgError> {
        if element >= self.n_elements {
            return Err(DgError::InvalidInput(format!(
                "element index {element} out of range for {} elements",
                self.n_elements
            )));
        }
        Ok(self.element_node_coordinates(element))
    }

    /// Physical coordinates of the nodes of `element`
    /// (alias for [`Dg1d::element_node_coordinates`]).
    ///
    /// # Panics
    ///
    /// Panics if `element >= n_elements()`.
    pub fn node_coordinates(&self, element: usize) -> Vec<f64> {
        self.element_node_coordinates(element)
    }

    /// Physical coordinates of the nodes of `element`
    /// (alias for [`Dg1d::element_node_coordinates`]).
    ///
    /// # Panics
    ///
    /// Panics if `element >= n_elements()`.
    pub fn element_nodes(&self, element: usize) -> Vec<f64> {
        self.element_node_coordinates(element)
    }

    /// Set the solution at every node from a closure of the physical
    /// coordinate `x`, and reset the simulation time to zero.
    pub fn set_initial<F>(&mut self, mut initial: F)
    where
        F: FnMut(f64) -> f64,
    {
        let n = self.nodes_per_element();
        for e in 0..self.n_elements {
            for i in 0..n {
                let x = self.node_x(e, i);
                self.solution[e * n + i] = initial(x);
            }
        }
        self.time = 0.0;
    }

    /// Nodal solution values, element-major:
    /// `solution()[e * nodes_per_element() + i]` is node `i` of element
    /// `e`.
    pub fn solution(&self) -> &[f64] {
        &self.solution
    }

    /// Nodal solution values (alias for [`Dg1d::solution`]).
    pub fn values(&self) -> &[f64] {
        &self.solution
    }

    /// Total integral of the solution over `[0, L]`, computed with the
    /// physical `LGL` quadrature weights `(h / 2) * w_i`.
    pub fn total_integral(&self) -> f64 {
        let n = self.nodes_per_element();
        let mut total = 0.0;
        for e in 0..self.n_elements {
            for i in 0..n {
                total += 0.5 * self.h * self.weights_ref[i] * self.solution[e * n + i];
            }
        }
        total
    }

    /// `L2` error against an exact-solution closure of `x`, computed
    /// with the nodal (physical `LGL`) quadrature weights:
    /// `sqrt(sum_e sum_i W_i (u_{e,i} - exact(x_{e,i}))^2)` with
    /// `W_i = (h / 2) * w_i`.
    pub fn l2_error<F>(&self, mut exact: F) -> f64
    where
        F: FnMut(f64) -> f64,
    {
        let n = self.nodes_per_element();
        let mut sum = 0.0;
        for e in 0..self.n_elements {
            for i in 0..n {
                let x = self.node_x(e, i);
                let diff = self.solution[e * n + i] - exact(x);
                sum += 0.5 * self.h * self.weights_ref[i] * diff * diff;
            }
        }
        sum.sqrt()
    }

    /// Semi-discrete right-hand side `du/dt` for a nodal state.
    ///
    /// Weak form on element `e` with test function `l_i`, lumped mass
    /// `W_i = (h / 2) w_i`, and upwind fluxes (speed is positive, so the
    /// flux at the right interface is the element's own right trace and
    /// at the left interface the left neighbour's right trace, wrapping
    /// periodically):
    ///
    /// ```text
    /// du_{e,i}/dt = (a / W_i) * (sum_k w_k D[k][i] u_{e,k}
    ///                            + delta_{i,0}   * u_{e-1,p}
    ///                            - delta_{i,p}   * u_{e,p})
    /// ```
    fn rhs(&self, state: &[f64]) -> Vec<f64> {
        let n = self.nodes_per_element();
        let mut out = vec![0.0; state.len()];
        for e in 0..self.n_elements {
            let elem = &state[e * n..(e + 1) * n];
            let prev = if e == 0 { self.n_elements - 1 } else { e - 1 };
            let left_upwind = state[prev * n + (n - 1)];
            for i in 0..n {
                let mut volume = 0.0;
                for (k, (&w_k, &u_k)) in self.weights_ref.iter().zip(elem.iter()).enumerate() {
                    volume += w_k * self.diff_matrix[k * n + i] * u_k;
                }
                let mut bracket = volume;
                if i == 0 {
                    bracket += left_upwind;
                }
                if i == n - 1 {
                    bracket -= elem[n - 1];
                }
                let phys_weight = 0.5 * self.h * self.weights_ref[i];
                out[e * n + i] = self.speed / phys_weight * bracket;
            }
        }
        out
    }

    /// Advance by one classical `RK4` step of size `dt`.
    fn step_dt(&mut self, dt: f64) {
        fn combine(base: &[f64], deriv: &[f64], scale: f64) -> Vec<f64> {
            base.iter()
                .zip(deriv.iter())
                .map(|(&u, &k)| u + scale * k)
                .collect()
        }
        let k1 = self.rhs(&self.solution);
        let stage = combine(&self.solution, &k1, 0.5 * dt);
        let k2 = self.rhs(&stage);
        let stage = combine(&self.solution, &k2, 0.5 * dt);
        let k3 = self.rhs(&stage);
        let stage = combine(&self.solution, &k3, dt);
        let k4 = self.rhs(&stage);
        for idx in 0..self.solution.len() {
            self.solution[idx] += dt / 6.0 * (k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]);
        }
        self.time += dt;
    }

    /// Advance one fixed `RK4` step of size [`Dg1d::dt`].
    pub fn step(&mut self) {
        self.step_dt(self.dt);
    }

    /// Advance `n_steps` fixed `RK4` steps.
    pub fn run(&mut self, n_steps: usize) {
        for _ in 0..n_steps {
            self.step();
        }
    }

    /// Advance `n_steps` fixed `RK4` steps
    /// (alias for [`Dg1d::run`]).
    pub fn run_steps(&mut self, n_steps: usize) {
        self.run(n_steps);
    }

    /// Advance until `end_time`, using fixed steps and one shortened
    /// final step when `end_time` is not a whole number of steps away.
    /// Does nothing when `end_time` is not after the current time.
    pub fn run_until(&mut self, end_time: f64) {
        while self.time < end_time {
            let remaining = end_time - self.time;
            self.step_dt(remaining.min(self.dt));
        }
    }

    /// Advance until `end_time` (alias for [`Dg1d::run_until`]).
    pub fn advance_to(&mut self, end_time: f64) {
        self.run_until(end_time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Sine wave of period `1` on `[0, 1]`.
    fn sine(x: f64) -> f64 {
        (TAU * x).sin()
    }

    /// Advect the sine wave on `[0, 1]` at speed `1` for exactly one
    /// period and return the solver and its `L2` error against the sine.
    fn advect_sine_one_period(n_elements: usize, degree: usize) -> (Dg1d, f64) {
        let mut solver = Dg1d::new(n_elements, degree, 1.0, 1.0).expect("valid solver");
        solver.set_initial(sine);
        let steps = (1.0 / solver.dt()).round() as usize;
        solver.run(steps);
        let error = solver.l2_error(sine);
        (solver, error)
    }

    #[test]
    fn lgl_nodes_and_weights_are_correct() {
        for degree in 1..=4usize {
            let solver = Dg1d::new(2, degree, 1.0, 1.0).expect("valid solver");
            let nodes = solver.lgl_nodes();
            let weights = solver.lgl_weights();
            assert_eq!(nodes.len(), degree + 1);
            assert_eq!(nodes[0], -1.0);
            assert_eq!(nodes[degree], 1.0);
            let weight_sum: f64 = weights.iter().sum();
            assert!(
                (weight_sum - 2.0).abs() < 1e-13,
                "degree {degree} sum {weight_sum}"
            );
            for &w in weights {
                assert!(w > 0.0);
            }
            for i in 0..degree {
                assert!(nodes[i] < nodes[i + 1]);
            }
        }
        // Analytic values: degree 2 nodes are -1, 0, 1 with weights
        // 1/3, 4/3, 1/3; degree 3 interior nodes are +/- 1/sqrt(5).
        let p2 = Dg1d::new(1, 2, 1.0, 1.0).expect("valid solver");
        assert!((p2.lgl_nodes()[1]).abs() < 1e-14);
        assert!((p2.lgl_weights()[0] - 1.0 / 3.0).abs() < 1e-14);
        assert!((p2.lgl_weights()[1] - 4.0 / 3.0).abs() < 1e-14);
        let p3 = Dg1d::new(1, 3, 1.0, 1.0).expect("valid solver");
        let interior = 1.0 / 5.0f64.sqrt();
        assert!((p3.lgl_nodes()[1] + interior).abs() < 1e-14);
        assert!((p3.lgl_nodes()[2] - interior).abs() < 1e-14);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(matches!(
            Dg1d::new(0, 2, 1.0, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 0, 1.0, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 5, 1.0, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, 0.0, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, -1.0, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, f64::NAN, 1.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, 1.0, 0.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, 1.0, -2.0),
            Err(DgError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg1d::new(8, 2, 1.0, f64::INFINITY),
            Err(DgError::InvalidInput(_))
        ));
        let err = Dg1d::new(0, 2, 1.0, 1.0).expect_err("zero elements");
        assert!(err.to_string().contains("n_elements"));
    }

    #[test]
    fn element_node_coordinates_span_the_domain() {
        let solver = Dg1d::new(4, 2, 2.0, 1.0).expect("valid solver");
        let first = solver.element_node_coordinates(0);
        assert!((first[0]).abs() < 1e-15);
        assert!((first[1] - 0.25).abs() < 1e-15);
        assert!((first[2] - 0.5).abs() < 1e-15);
        let last = solver.element_node_coordinates(3);
        assert!((last[0] - 1.5).abs() < 1e-15);
        assert!((last[2] - 2.0).abs() < 1e-15);
        assert_eq!(solver.node_coordinates(3), last);
        assert_eq!(solver.element_nodes(0), first);
        assert!(matches!(
            solver.try_element_node_coordinates(4),
            Err(DgError::InvalidInput(_))
        ));
    }

    #[test]
    fn time_step_uses_degree_squared() {
        let solver = Dg1d::new(16, 2, 1.0, 2.0).expect("valid solver");
        let expected = CFL * solver.element_width() / (2.0 * 4.0);
        assert!((solver.dt() - expected).abs() < 1e-18);
    }

    #[test]
    fn sine_one_period_degree2_16_elements() {
        let (solver, error) = advect_sine_one_period(16, 2);
        println!("degree 2, 16 elements, one period: L2 error = {error:.6e}");
        assert!((solver.time() - 1.0).abs() < 1e-9);
        assert!(error < 1e-3, "L2 error {error} not below 1e-3");
    }

    #[test]
    fn sine_convergence_under_refinement() {
        let mut errors = Vec::new();
        for n_elements in [8usize, 16, 32] {
            let (_, error) = advect_sine_one_period(n_elements, 2);
            println!("degree 2, {n_elements} elements: L2 error = {error:.6e}");
            errors.push(error);
        }
        assert!(errors[0] > errors[1], "{errors:?}");
        assert!(errors[1] > errors[2], "{errors:?}");
        let ratio1 = errors[0] / errors[1];
        let ratio2 = errors[1] / errors[2];
        println!("refinement ratios: {ratio1:.3} and {ratio2:.3}");
        assert!(ratio1 > 3.0, "ratio {ratio1} not above 3");
        assert!(ratio2 > 3.0, "ratio {ratio2} not above 3");
    }

    #[test]
    fn total_integral_is_conserved() {
        let mut solver = Dg1d::new(16, 2, 1.0, 1.0).expect("valid solver");
        solver.set_initial(|x| 2.0 + sine(x));
        let before = solver.total_integral();
        let steps = (1.0 / solver.dt()).round() as usize;
        solver.run(steps);
        let after = solver.total_integral();
        let relative = (after - before).abs() / before.abs();
        println!(
            "integral before = {before:.15}, after = {after:.15}, relative drift = {relative:.3e}"
        );
        assert!(relative < 1e-12, "relative drift {relative}");
    }

    #[test]
    fn constant_state_is_preserved() {
        let mut solver = Dg1d::new(8, 3, 1.0, 1.0).expect("valid solver");
        solver.set_initial(|_| 3.25);
        solver.run(200);
        let max_deviation = solver
            .solution()
            .iter()
            .map(|&u| (u - 3.25).abs())
            .fold(0.0_f64, f64::max);
        println!("constant state max deviation after 200 steps = {max_deviation:.3e}");
        assert!(max_deviation < 1e-14, "deviation {max_deviation}");
        assert!((solver.total_integral() - 3.25).abs() < 1e-13);
    }

    #[test]
    fn degree3_beats_degree1_by_factor_five() {
        let (_, error1) = advect_sine_one_period(16, 1);
        let (_, error3) = advect_sine_one_period(16, 3);
        println!("16 elements: degree 1 L2 error = {error1:.6e}, degree 3 L2 error = {error3:.6e}");
        assert!(
            error3 < error1 / 5.0,
            "degree3 {error3} vs degree1 {error1}"
        );
    }

    #[test]
    fn step_advances_time_and_run_until_lands_on_target() {
        let mut solver = Dg1d::new(8, 2, 1.0, 1.0).expect("valid solver");
        solver.set_initial(sine);
        solver.step();
        assert!((solver.time() - solver.dt()).abs() < 1e-15);
        solver.run_until(0.01);
        assert!((solver.time() - 0.01).abs() < 1e-12);
    }
}
