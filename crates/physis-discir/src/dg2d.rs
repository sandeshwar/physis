//! Two-dimensional discontinuous Galerkin method for linear
//! advection-diffusion on rectangular elements.
//!
//! The equation is `u_t + a*u_x + b*u_y = nu*(u_xx + u_yy)` on the
//! periodic rectangle `[0, Lx] x [0, Ly]`, with velocity
//! `(a, b)` of either sign (or zero) and diffusivity `nu >= 0`.
//! The rectangle is split into `nx * ny` uniform elements of size
//! `hx = Lx / nx` by `hy = Ly / ny`. On every element the solution
//! is represented nodally on the tensor product of one-dimensional
//! Legendre-Gauss-Lobatto (LGL) node sets: `(p + 1) x (p + 1)` nodes
//! for polynomial degree `p` in `1..=3`. The LGL nodes include the
//! element endpoints, so face traces are nodal values on the face.
//!
//! Note on reuse: the LGL helpers in `dg.rs` (`legendre_and_derivative`,
//! `lgl_nodes_weights`, `differentiation_matrix`) are private to that
//! module (plain `fn`, not `pub`), so they are not importable from
//! here. The minimal LGL computation (Legendre recurrence, Newton
//! iteration for the interior nodes, barycentric differentiation
//! matrix) is therefore duplicated locally below, following the same
//! formulas as `dg.rs`.
//!
//! Time integration uses classical explicit RK4. The stable step
//! combines an advective limit (velocity sum over the smallest
//! element width, degree-plus-one squared in the denominator) with
//! a diffusive limit:
//!
//! ```text
//! h       = min(hx, hy)
//! dt_adv  = CFL * h / ((|a| + |b|) * (p + 1)^2)     (velocity nonzero)
//! dt_diff = CFL * h^2 / (nu * (p + 1)^4)            (nu > 0)
//! dt      = min(dt_adv, dt_diff),  CFL = 0.1.
//! ```
//!
//! See `Dg2d::stable_dt`. With `CFL = 0.1` this is conservative for
//! RK4 with the nodal DG operator at the supported degrees.
//!
//! The semi-discrete scheme is the nodal weak form with a diagonal
//! (lumped) mass matrix from tensor-product LGL quadrature. On every
//! face the advection numerical flux is the upwind value, split by
//! the sign of the velocity component normal to that face (for an
//! x-face the sign of `a`, for a y-face the sign of `b`); periodicity
//! wraps the fluxes and traces at the domain ends. Diffusion uses
//! the symmetric interior penalty Galerkin (SIPG) form: a volume
//! term `nu * integral(grad phi . grad u)` on every element and, on
//! every face, the symmetrized average-flux terms together with a
//! penalty term with coefficient (per face orientation)
//!
//! ```text
//! tau_x = nu * sigma * p^2 / hx   on x-faces,
//! tau_y = nu * sigma * p^2 / hy   on y-faces,
//! ```
//!
//! with the documented constant `DIFFUSION_PENALTY_SIGMA` (= 10) for
//! `sigma`, as in the one-dimensional solver. When `nu == 0` every
//! diffusion term is skipped, so the advection-only path is used.
//! For degree `p` and a smooth solution the advection `L2` error is
//! `O(h^(p+1))` (with RK4 contributing an `O(dt^4)` term), and the
//! SIPG discretization is likewise consistent of high order.
//! The scheme conserves the total integral on the periodic domain
//! (all face contributions telescope) and preserves constant states.

use std::f64::consts::PI;
use std::fmt;

/// CFL number used for the explicit time step; see `Dg2d::stable_dt`.
pub const CFL: f64 = 0.1;

/// Penalty strength `sigma` in the SIPG diffusion penalties
/// `tau_x = nu * sigma * p^2 / hx` and `tau_y = nu * sigma * p^2 / hy`.
/// The value `10` is the documented constant used here (matching
/// `dg`); it must be large enough for the SIPG form to be coercive
/// for the supported degrees `1..=3`.
pub const DIFFUSION_PENALTY_SIGMA: f64 = 10.0;

/// Error returned by `Dg2d` construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dg2dError {
    /// An input (element counts, degree, domain lengths, velocity
    /// or diffusivity) is outside the supported range; the payload
    /// describes the problem.
    InvalidInput(String),
}

impl fmt::Display for Dg2dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dg2dError::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for Dg2dError {}

/// Evaluate the Legendre polynomial `P_n(x)` and its derivative by
/// the three-term recurrence. Duplicated from `dg.rs` (private there).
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

/// LGL nodes and quadrature weights on `[-1, 1]` for the given
/// polynomial degree: endpoints plus roots of `P_degree` derivative
/// found by Newton iteration, weights
/// `w_i = 2 / (degree (degree + 1) [P_degree(x_i)]^2)`.
/// Duplicated from `dg.rs` (private there).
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

/// Differentiation matrix `D[i][j] = l_j(x_i)` derivative for the
/// Lagrange basis on `nodes`, via barycentric weights; the diagonal
/// is the negative row sum so constant states differentiate to zero.
/// Duplicated from `dg.rs` (private there).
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

/// Combined stable step: minimum of the advective limit
/// `cfl * h_min / ((|a| + |b|) * (p + 1)^2)` (only when the velocity
/// is nonzero) and the diffusive limit
/// `cfl * h_min^2 / (nu * (p + 1)^4)` (only when `nu > 0`), where
/// `h_min = min(hx, hy)`. Returns `0.0` for a non-positive or
/// non-finite `cfl`, and infinity for the stationary solver
/// (zero velocity and `nu == 0`).
fn stable_dt_for(h_min: f64, degree: usize, velocity: [f64; 2], nu: f64, cfl: f64) -> f64 {
    if !cfl.is_finite() || cfl <= 0.0 {
        return 0.0;
    }
    let p_plus_one = degree as f64 + 1.0;
    let speed_sum = velocity[0].abs() + velocity[1].abs();
    let advective = if speed_sum > 0.0 {
        cfl * h_min / (speed_sum * p_plus_one * p_plus_one)
    } else {
        f64::INFINITY
    };
    if nu <= 0.0 {
        return advective;
    }
    let diffusive = cfl * h_min * h_min / (nu * p_plus_one * p_plus_one * p_plus_one * p_plus_one);
    advective.min(diffusive)
}

/// Two-dimensional nodal DG solver for
/// `u_t + a*u_x + b*u_y = nu*(u_xx + u_yy)` on the periodic rectangle
/// `[0, Lx] x [0, Ly]`, with velocity `(a, b)` of any sign and
/// diffusivity `nu >= 0` (`nu = 0`: pure advection; zero velocity
/// with `nu > 0`: pure diffusion).
///
/// The solution is stored element-major with node index `j` in y
/// slower than node index `i` in x: the value at node `(i, j)` of
/// element `(ex, ey)` is at
/// `solution()[((ey * nx + ex) * (p + 1) + j) * (p + 1) + i]`,
/// where `n = p + 1` is the number of nodes per direction.
#[derive(Debug, Clone)]
pub struct Dg2d {
    n_elements_x: usize,
    n_elements_y: usize,
    degree: usize,
    length_x: f64,
    length_y: f64,
    velocity: [f64; 2],
    nu: f64,
    hx: f64,
    hy: f64,
    dt: f64,
    time: f64,
    nodes_ref: Vec<f64>,
    weights_ref: Vec<f64>,
    diff_matrix: Vec<f64>,
    solution: Vec<f64>,
}

impl Dg2d {
    /// Create a solver with `n_elements_x` by `n_elements_y` uniform
    /// rectangular elements on `[0, length_x] x [0, length_y]`,
    /// tensor-product polynomial `degree` in `1..=3`, velocity
    /// `(a, b)` (each component finite, any sign or zero) and
    /// diffusivity `nu >= 0` given directly. This is the primary
    /// constructor API; `with_diffusivity` is also provided for
    /// parity with the one-dimensional solver.
    ///
    /// The stored step is `stable_dt(CFL)`. The solution starts at
    /// zero; call `set_initial` next. Zero velocity with `nu == 0`
    /// is stationary (infinite stable step, zero right-hand side).
    ///
    /// # Errors
    ///
    /// Returns `Dg2dError::InvalidInput` if an element count is zero,
    /// the degree is outside `1..=3`, a length is not positive and
    /// finite, a velocity component is not finite, or `nu` is
    /// negative or not finite.
    pub fn new(
        n_elements_x: usize,
        n_elements_y: usize,
        degree: usize,
        length_x: f64,
        length_y: f64,
        velocity: [f64; 2],
        nu: f64,
    ) -> Result<Self, Dg2dError> {
        if n_elements_x == 0 {
            return Err(Dg2dError::InvalidInput(
                "n_elements_x must be at least 1".to_string(),
            ));
        }
        if n_elements_y == 0 {
            return Err(Dg2dError::InvalidInput(
                "n_elements_y must be at least 1".to_string(),
            ));
        }
        if !(1..=3).contains(&degree) {
            return Err(Dg2dError::InvalidInput(format!(
                "degree must be between 1 and 3, got {degree}"
            )));
        }
        if !length_x.is_finite() || length_x <= 0.0 {
            return Err(Dg2dError::InvalidInput(format!(
                "domain length_x must be positive and finite, got {length_x}"
            )));
        }
        if !length_y.is_finite() || length_y <= 0.0 {
            return Err(Dg2dError::InvalidInput(format!(
                "domain length_y must be positive and finite, got {length_y}"
            )));
        }
        if !velocity[0].is_finite() || !velocity[1].is_finite() {
            return Err(Dg2dError::InvalidInput(format!(
                "velocity components must be finite, got {velocity:?}"
            )));
        }
        if !nu.is_finite() || nu < 0.0 {
            return Err(Dg2dError::InvalidInput(format!(
                "diffusivity nu must be finite and nonnegative, got {nu}"
            )));
        }
        let (nodes_ref, weights_ref) = lgl_nodes_weights(degree);
        let diff_matrix = differentiation_matrix(&nodes_ref);
        let hx = length_x / n_elements_x as f64;
        let hy = length_y / n_elements_y as f64;
        let dt = stable_dt_for(hx.min(hy), degree, velocity, nu, CFL);
        let n_nodes = nodes_ref.len();
        Ok(Self {
            n_elements_x,
            n_elements_y,
            degree,
            length_x,
            length_y,
            velocity,
            nu,
            hx,
            hy,
            dt,
            time: 0.0,
            nodes_ref,
            weights_ref,
            diff_matrix,
            solution: vec![0.0; n_elements_x * n_elements_y * n_nodes * n_nodes],
        })
    }

    /// Number of elements in x.
    pub fn n_elements_x(&self) -> usize {
        self.n_elements_x
    }

    /// Number of elements in y.
    pub fn n_elements_y(&self) -> usize {
        self.n_elements_y
    }

    /// Element counts as `(nx, ny)`.
    pub fn dims(&self) -> (usize, usize) {
        (self.n_elements_x, self.n_elements_y)
    }

    /// Polynomial degree per element direction.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Number of nodal values per direction, `degree + 1`.
    pub fn nodes_per_direction(&self) -> usize {
        self.nodes_ref.len()
    }

    /// Number of nodal values per tensor-product element,
    /// `(degree + 1)^2`.
    pub fn nodes_per_element(&self) -> usize {
        let n = self.nodes_per_direction();
        n * n
    }

    /// Domain length in x; the domain is `[0, Lx] x [0, Ly]`.
    pub fn length_x(&self) -> f64 {
        self.length_x
    }

    /// Domain length in y.
    pub fn length_y(&self) -> f64 {
        self.length_y
    }

    /// Domain lengths as `[Lx, Ly]`.
    pub fn lengths(&self) -> [f64; 2] {
        [self.length_x, self.length_y]
    }

    /// Velocity `(a, b)` in `u_t + a*u_x + b*u_y = nu*Laplacian(u)`.
    pub fn velocity(&self) -> [f64; 2] {
        self.velocity
    }

    /// Diffusivity `nu` (`0` means pure advection).
    pub fn nu(&self) -> f64 {
        self.nu
    }

    /// Diffusivity `nu` (alias for `nu()`).
    pub fn diffusivity(&self) -> f64 {
        self.nu
    }

    /// Element width in x, `hx = Lx / nx`.
    pub fn element_width_x(&self) -> f64 {
        self.hx
    }

    /// Element height in y, `hy = Ly / ny`.
    pub fn element_width_y(&self) -> f64 {
        self.hy
    }

    /// Element sizes as `(hx, hy)`.
    pub fn element_widths(&self) -> (f64, f64) {
        (self.hx, self.hy)
    }

    /// Builder: set the diffusivity `nu` and return the solver, with
    /// its stored step updated to `stable_dt(CFL)`. With `nu = 0` the
    /// result is bitwise identical to an advection-only solver.
    ///
    /// # Errors
    ///
    /// Returns `Dg2dError::InvalidInput` if `nu` is negative or
    /// non-finite.
    pub fn with_diffusivity(mut self, nu: f64) -> Result<Self, Dg2dError> {
        if !nu.is_finite() || nu < 0.0 {
            return Err(Dg2dError::InvalidInput(format!(
                "diffusivity nu must be finite and nonnegative, got {nu}"
            )));
        }
        self.nu = nu;
        self.dt = self.stable_dt(CFL);
        Ok(self)
    }

    /// Combined explicit RK4 step-size restriction for the given
    /// `cfl` number: the minimum of the advective limit
    /// `cfl * h_min / ((|a| + |b|) * (p + 1)^2)` (only when the
    /// velocity is nonzero) and the diffusive limit
    /// `cfl * h_min^2 / (nu * (p + 1)^4)` (only when `nu > 0`), with
    /// `h_min = min(hx, hy)` and `p` the degree. Returns `0.0` if
    /// `cfl` is not positive and finite, and infinity only for the
    /// stationary solver (zero velocity and `nu = 0`).
    pub fn stable_dt(&self, cfl: f64) -> f64 {
        stable_dt_for(
            self.hx.min(self.hy),
            self.degree,
            self.velocity,
            self.nu,
            cfl,
        )
    }

    /// Stored fixed RK4 step, `stable_dt(CFL)`. Infinite only for
    /// the stationary zero-velocity, `nu = 0` solver.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Stored step (alias for `dt()`).
    pub fn time_step(&self) -> f64 {
        self.dt
    }

    /// Current simulation time.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Reference-element LGL nodes on `[-1, 1]`, increasing order.
    pub fn lgl_nodes(&self) -> &[f64] {
        &self.nodes_ref
    }

    /// Reference-element LGL quadrature weights on `[-1, 1]`.
    pub fn lgl_weights(&self) -> &[f64] {
        &self.weights_ref
    }

    /// Physical x coordinate of node `i` in element column `ex`.
    fn node_x(&self, ex: usize, i: usize) -> f64 {
        ex as f64 * self.hx + 0.5 * self.hx * (self.nodes_ref[i] + 1.0)
    }

    /// Physical y coordinate of node `j` in element row `ey`.
    fn node_y(&self, ey: usize, j: usize) -> f64 {
        ey as f64 * self.hy + 0.5 * self.hy * (self.nodes_ref[j] + 1.0)
    }

    /// Physical coordinates of one node: node `i` in x and node `j`
    /// in y of element `(ex, ey)`.
    ///
    /// # Panics
    ///
    /// Panics if any index is out of range.
    pub fn node_coordinate(&self, ex: usize, ey: usize, i: usize, j: usize) -> (f64, f64) {
        assert!(
            ex < self.n_elements_x && ey < self.n_elements_y,
            "element index ({ex}, {ey}) out of range for {} by {} elements",
            self.n_elements_x,
            self.n_elements_y
        );
        assert!(
            i < self.nodes_per_direction() && j < self.nodes_per_direction(),
            "node index ({i}, {j}) out of range for {} nodes per direction",
            self.nodes_per_direction()
        );
        (self.node_x(ex, i), self.node_y(ey, j))
    }

    /// Physical coordinates of the nodes of element `(ex, ey)`, in
    /// y-major then x order (the same order as storage): entry
    /// `j * (p + 1) + i` is node `(i, j)`.
    ///
    /// # Panics
    ///
    /// Panics if `ex` or `ey` is out of range; use
    /// `try_element_node_coordinates` for a checked variant.
    pub fn element_node_coordinates(&self, ex: usize, ey: usize) -> Vec<(f64, f64)> {
        assert!(
            ex < self.n_elements_x && ey < self.n_elements_y,
            "element index ({ex}, {ey}) out of range for {} by {} elements",
            self.n_elements_x,
            self.n_elements_y
        );
        let n = self.nodes_per_direction();
        let mut coords = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                coords.push((self.node_x(ex, i), self.node_y(ey, j)));
            }
        }
        coords
    }

    /// Checked variant of `element_node_coordinates`.
    pub fn try_element_node_coordinates(
        &self,
        ex: usize,
        ey: usize,
    ) -> Result<Vec<(f64, f64)>, Dg2dError> {
        if ex >= self.n_elements_x || ey >= self.n_elements_y {
            return Err(Dg2dError::InvalidInput(format!(
                "element index ({ex}, {ey}) out of range for {} by {} elements",
                self.n_elements_x, self.n_elements_y
            )));
        }
        Ok(self.element_node_coordinates(ex, ey))
    }

    /// Physical coordinates of the nodes of element `(ex, ey)`
    /// (alias for `element_node_coordinates`).
    ///
    /// # Panics
    ///
    /// Panics if `ex` or `ey` is out of range.
    pub fn nodal_coordinates(&self, ex: usize, ey: usize) -> Vec<(f64, f64)> {
        self.element_node_coordinates(ex, ey)
    }

    /// Set the solution at every node from a closure of the physical
    /// coordinates `(x, y)`, and reset the simulation time to zero.
    pub fn set_initial<F>(&mut self, mut initial: F)
    where
        F: FnMut(f64, f64) -> f64,
    {
        let n = self.nodes_per_direction();
        let nn = n * n;
        for ey in 0..self.n_elements_y {
            for ex in 0..self.n_elements_x {
                let base = (ey * self.n_elements_x + ex) * nn;
                for j in 0..n {
                    for i in 0..n {
                        let x = self.node_x(ex, i);
                        let y = self.node_y(ey, j);
                        self.solution[base + j * n + i] = initial(x, y);
                    }
                }
            }
        }
        self.time = 0.0;
    }

    /// Nodal solution values, element-major as documented on the
    /// struct.
    pub fn solution(&self) -> &[f64] {
        &self.solution
    }

    /// Nodal solution values (alias for `solution()`).
    pub fn values(&self) -> &[f64] {
        &self.solution
    }

    /// Total integral of the solution over the rectangle, with the
    /// tensor-product physical LGL weights `(hx/2) w_i (hy/2) w_j`.
    pub fn total_integral(&self) -> f64 {
        let n = self.nodes_per_direction();
        let nn = n * n;
        let mut total = 0.0;
        for e in 0..self.n_elements_x * self.n_elements_y {
            let base = e * nn;
            for j in 0..n {
                for i in 0..n {
                    total += 0.5
                        * self.hx
                        * self.weights_ref[i]
                        * 0.5
                        * self.hy
                        * self.weights_ref[j]
                        * self.solution[base + j * n + i];
                }
            }
        }
        total
    }

    /// `L2` error against an exact-solution closure of `(x, y)`,
    /// with the tensor-product nodal quadrature weights.
    pub fn l2_error<F>(&self, mut exact: F) -> f64
    where
        F: FnMut(f64, f64) -> f64,
    {
        let n = self.nodes_per_direction();
        let nn = n * n;
        let mut sum = 0.0;
        for ey in 0..self.n_elements_y {
            for ex in 0..self.n_elements_x {
                let base = (ey * self.n_elements_x + ex) * nn;
                for j in 0..n {
                    for i in 0..n {
                        let x = self.node_x(ex, i);
                        let y = self.node_y(ey, j);
                        let diff = self.solution[base + j * n + i] - exact(x, y);
                        sum += 0.5
                            * self.hx
                            * self.weights_ref[i]
                            * 0.5
                            * self.hy
                            * self.weights_ref[j]
                            * diff
                            * diff;
                    }
                }
            }
        }
        sum.sqrt()
    }

    /// Semi-discrete right-hand side `du/dt` for a nodal state.
    ///
    /// Advection weak form on element `(ex, ey)` with test function
    /// `l_i(xi) l_j(eta)` and lumped mass
    /// `W_ij = (hx/2) w_i (hy/2) w_j`: the volume contribution uses
    /// the transposed tensor form
    /// `sum_k w_k D[k][i] u_{k,j}` in x (resp. y) and the face
    /// terms carry the upwind traces selected per face by the sign
    /// of `a` (x-faces) or `b` (y-faces). Diffusion (only when
    /// `nu > 0`) adds `-A(u, phi_ij) / W_ij`, where `A` is the SIPG
    /// bilinear form: volume integrals
    /// `(hy/hx) w_j sum_k w_k D[k][i] (D_x u)_{k,j}` and
    /// `(hx/hy) w_i sum_l w_l D[l][j] (D_y u)_{i,l}` (reference
    /// gradients `D_x u`, `D_y u`), symmetrization terms with the
    /// averaged test gradients `(1/hx) D[p][i]` etc. times the jumps
    /// oriented minus-minus-plus along each axis, average physical
    /// fluxes `(ref_grad^- + ref_grad^+) / h`, and penalties
    /// `tau_x`, `tau_y` with `DIFFUSION_PENALTY_SIGMA`. When
    /// `nu == 0` every diffusion term is skipped.
    fn rhs(&self, state: &[f64]) -> Vec<f64> {
        let n = self.nodes_per_direction();
        let nn = n * n;
        let p = n - 1;
        let nx = self.n_elements_x;
        let ny = self.n_elements_y;
        let a = self.velocity[0];
        let b = self.velocity[1];
        let has_diffusion = self.nu > 0.0;
        let mut grad_x: Vec<f64> = Vec::new();
        let mut grad_y: Vec<f64> = Vec::new();
        if has_diffusion {
            grad_x = vec![0.0; state.len()];
            grad_y = vec![0.0; state.len()];
            for e in 0..nx * ny {
                let base = e * nn;
                for j in 0..n {
                    for k in 0..n {
                        let mut sum = 0.0;
                        for m in 0..n {
                            sum += self.diff_matrix[k * n + m] * state[base + j * n + m];
                        }
                        grad_x[base + j * n + k] = sum;
                    }
                }
                for i in 0..n {
                    for l in 0..n {
                        let mut sum = 0.0;
                        for m in 0..n {
                            sum += self.diff_matrix[l * n + m] * state[base + m * n + i];
                        }
                        grad_y[base + l * n + i] = sum;
                    }
                }
            }
        }
        let degree_f = self.degree as f64;
        let tau_x = if has_diffusion {
            self.nu * DIFFUSION_PENALTY_SIGMA * degree_f * degree_f / self.hx
        } else {
            0.0
        };
        let tau_y = if has_diffusion {
            self.nu * DIFFUSION_PENALTY_SIGMA * degree_f * degree_f / self.hy
        } else {
            0.0
        };
        let mut out = vec![0.0; state.len()];
        for ey in 0..ny {
            let ey_p = if ey + 1 == ny { 0 } else { ey + 1 };
            let ey_m = if ey == 0 { ny - 1 } else { ey - 1 };
            for ex in 0..nx {
                let ex_p = if ex + 1 == nx { 0 } else { ex + 1 };
                let ex_m = if ex == 0 { nx - 1 } else { ex - 1 };
                let base = (ey * nx + ex) * nn;
                let base_r = (ey * nx + ex_p) * nn;
                let base_l = (ey * nx + ex_m) * nn;
                let base_t = (ey_p * nx + ex) * nn;
                let base_b = (ey_m * nx + ex) * nn;
                // Upwind traces per face node (advection), selected
                // by the sign of the normal velocity component.
                let mut up_left = [0.0; 4];
                let mut up_right = [0.0; 4];
                let mut up_bottom = [0.0; 4];
                let mut up_top = [0.0; 4];
                if a > 0.0 {
                    for j in 0..n {
                        up_left[j] = state[base_l + j * n + p];
                        up_right[j] = state[base + j * n + p];
                    }
                } else if a < 0.0 {
                    for j in 0..n {
                        up_left[j] = state[base + j * n];
                        up_right[j] = state[base_r + j * n];
                    }
                }
                if b > 0.0 {
                    for i in 0..n {
                        up_bottom[i] = state[base_b + p * n + i];
                        up_top[i] = state[base + p * n + i];
                    }
                } else if b < 0.0 {
                    up_bottom[..n].copy_from_slice(&state[base..base + n]);
                    up_top[..n].copy_from_slice(&state[base_t..base_t + n]);
                }
                // SIPG jumps (minus minus plus along each axis) and
                // average physical gradients at the four faces.
                let mut jump_right = [0.0; 4];
                let mut jump_left = [0.0; 4];
                let mut jump_top = [0.0; 4];
                let mut jump_bottom = [0.0; 4];
                let mut avg_gx_right = [0.0; 4];
                let mut avg_gx_left = [0.0; 4];
                let mut avg_gy_top = [0.0; 4];
                let mut avg_gy_bottom = [0.0; 4];
                if has_diffusion {
                    for j in 0..n {
                        jump_right[j] = state[base + j * n + p] - state[base_r + j * n];
                        jump_left[j] = state[base_l + j * n + p] - state[base + j * n];
                        avg_gx_right[j] =
                            (grad_x[base + j * n + p] + grad_x[base_r + j * n]) / self.hx;
                        avg_gx_left[j] =
                            (grad_x[base_l + j * n + p] + grad_x[base + j * n]) / self.hx;
                    }
                    for i in 0..n {
                        jump_top[i] = state[base + p * n + i] - state[base_t + i];
                        jump_bottom[i] = state[base_b + p * n + i] - state[base + i];
                        avg_gy_top[i] = (grad_y[base + p * n + i] + grad_y[base_t + i]) / self.hy;
                        avg_gy_bottom[i] =
                            (grad_y[base_b + p * n + i] + grad_y[base + i]) / self.hy;
                    }
                }
                for j in 0..n {
                    for i in 0..n {
                        let mut adv_vol_x = 0.0;
                        let mut adv_vol_y = 0.0;
                        for k in 0..n {
                            adv_vol_x += self.weights_ref[k]
                                * self.diff_matrix[k * n + i]
                                * state[base + j * n + k];
                        }
                        for l in 0..n {
                            adv_vol_y += self.weights_ref[l]
                                * self.diff_matrix[l * n + j]
                                * state[base + l * n + i];
                        }
                        let face_x = (if i == 0 { up_left[j] } else { 0.0 })
                            - (if i == p { up_right[j] } else { 0.0 });
                        let face_y = (if j == 0 { up_bottom[i] } else { 0.0 })
                            - (if j == p { up_top[i] } else { 0.0 });
                        let phys_weight = 0.5
                            * self.hx
                            * self.weights_ref[i]
                            * 0.5
                            * self.hy
                            * self.weights_ref[j];
                        let mut value =
                            (a * 0.5 * self.hy * self.weights_ref[j] * (adv_vol_x + face_x)
                                + b * 0.5 * self.hx * self.weights_ref[i] * (adv_vol_y + face_y))
                                / phys_weight;
                        if has_diffusion {
                            let mut vol_x = 0.0;
                            let mut vol_y = 0.0;
                            for k in 0..n {
                                vol_x += self.weights_ref[k]
                                    * self.diff_matrix[k * n + i]
                                    * grad_x[base + j * n + k];
                            }
                            for l in 0..n {
                                vol_y += self.weights_ref[l]
                                    * self.diff_matrix[l * n + j]
                                    * grad_y[base + l * n + i];
                            }
                            // Tensor-product quadrature: the transverse
                            // weight (w_j for x, w_i for y) from the
                            // Kronecker delta on the other direction.
                            vol_x *= (self.hy / self.hx) * self.weights_ref[j];
                            vol_y *= (self.hx / self.hy) * self.weights_ref[i];
                            let mut diffusion = -self.nu * (vol_x + vol_y);
                            diffusion += self.nu * (0.5 * self.hy * self.weights_ref[j]) / self.hx
                                * (self.diff_matrix[p * n + i] * jump_right[j]
                                    + self.diff_matrix[i] * jump_left[j]);
                            diffusion += self.nu * (0.5 * self.hx * self.weights_ref[i]) / self.hy
                                * (self.diff_matrix[p * n + j] * jump_top[i]
                                    + self.diff_matrix[j] * jump_bottom[i]);
                            if i == p {
                                diffusion += 0.5
                                    * self.hy
                                    * self.weights_ref[j]
                                    * (self.nu * avg_gx_right[j] - tau_x * jump_right[j]);
                            }
                            if i == 0 {
                                diffusion += 0.5
                                    * self.hy
                                    * self.weights_ref[j]
                                    * (-self.nu * avg_gx_left[j] + tau_x * jump_left[j]);
                            }
                            if j == p {
                                diffusion += 0.5
                                    * self.hx
                                    * self.weights_ref[i]
                                    * (self.nu * avg_gy_top[i] - tau_y * jump_top[i]);
                            }
                            if j == 0 {
                                diffusion += 0.5
                                    * self.hx
                                    * self.weights_ref[i]
                                    * (-self.nu * avg_gy_bottom[i] + tau_y * jump_bottom[i]);
                            }
                            value += diffusion / phys_weight;
                        }
                        out[base + j * n + i] = value;
                    }
                }
            }
        }
        out
    }

    /// Advance by one classical RK4 step of size `dt`. A non-finite
    /// `dt` (the stationary solver step) is a no-op.
    fn step_dt(&mut self, dt: f64) {
        if !dt.is_finite() {
            return;
        }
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

    /// Advance one explicit RK4 step of size `dt`. For the stationary
    /// solver a non-finite `dt` is a no-op.
    pub fn step(&mut self, dt: f64) {
        self.step_dt(dt);
    }

    /// Advance one RK4 step of the stored stable size `dt()`.
    pub fn step_stable(&mut self) {
        let dt = self.dt;
        self.step_dt(dt);
    }

    /// Advance `n_steps` RK4 steps of explicit size `dt`.
    pub fn run(&mut self, n_steps: usize, dt: f64) {
        for _ in 0..n_steps {
            self.step_dt(dt);
        }
    }

    /// Advance until `end_time`, using the stored stable step
    /// `stable_dt(CFL)` and one shortened final step when needed.
    /// Does nothing when `end_time` is not after the current time.
    pub fn run_until(&mut self, end_time: f64) {
        while self.time < end_time {
            let remaining = end_time - self.time;
            let dt = remaining.min(self.dt);
            if !dt.is_finite() || dt <= 0.0 {
                if self.dt.is_infinite() && remaining.is_finite() {
                    self.step_dt(remaining);
                }
                break;
            }
            self.step_dt(dt);
        }
    }

    /// Advance until `end_time` (alias for `run_until`).
    pub fn advance_to(&mut self, end_time: f64) {
        self.run_until(end_time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Sine product of period `1` in each direction on the unit square.
    fn sine2(x: f64, y: f64) -> f64 {
        (TAU * x).sin() * (TAU * y).sin()
    }

    /// `L2` norm of the numerical solution.
    fn l2_norm(solver: &Dg2d) -> f64 {
        solver.l2_error(|_, _| 0.0)
    }

    /// Advect the sine product at integer velocity for `t = 1` on the
    /// unit square (exact solution returns to the initial state for
    /// any integer velocity components) and return solver and error.
    fn advect_one_period(n_elements: usize, degree: usize, velocity: [f64; 2]) -> (Dg2d, f64) {
        let mut solver = Dg2d::new(n_elements, n_elements, degree, 1.0, 1.0, velocity, 0.0)
            .expect("valid solver");
        solver.set_initial(sine2);
        solver.run_until(1.0);
        let error = solver.l2_error(sine2);
        (solver, error)
    }

    #[test]
    fn lgl_nodes_and_weights_are_correct() {
        for degree in 1..=3usize {
            let solver = Dg2d::new(2, 2, degree, 1.0, 1.0, [1.0, 1.0], 0.0).expect("valid solver");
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
        let p2 = Dg2d::new(1, 1, 2, 1.0, 1.0, [1.0, 0.0], 0.0).expect("valid solver");
        assert!(p2.lgl_nodes()[1].abs() < 1e-14);
        assert!((p2.lgl_weights()[0] - 1.0 / 3.0).abs() < 1e-14);
        assert!((p2.lgl_weights()[1] - 4.0 / 3.0).abs() < 1e-14);
        let p3 = Dg2d::new(1, 1, 3, 1.0, 1.0, [1.0, 0.0], 0.0).expect("valid solver");
        let interior = 1.0 / 5.0f64.sqrt();
        assert!((p3.lgl_nodes()[1] + interior).abs() < 1e-14);
        assert!((p3.lgl_nodes()[2] - interior).abs() < 1e-14);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(matches!(
            Dg2d::new(0, 4, 2, 1.0, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 0, 2, 1.0, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 0, 1.0, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 4, 1.0, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 0.0, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 1.0, -1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, f64::NAN, 1.0, [1.0, 1.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 1.0, 1.0, [f64::INFINITY, 0.0], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 1.0, 1.0, [0.0, f64::NAN], 0.0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 1.0, 1.0, [1.0, 1.0], -0.1),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg2d::new(4, 4, 2, 1.0, 1.0, [1.0, 1.0], f64::NAN),
            Err(Dg2dError::InvalidInput(_))
        ));
        // Negative velocity components are valid (upwind split by sign).
        assert!(Dg2d::new(4, 4, 2, 1.0, 1.0, [-1.0, 0.5], 0.0).is_ok());
        assert!(Dg2d::new(4, 4, 2, 1.0, 1.0, [0.0, 0.0], 0.0).is_ok());
        let err = Dg2d::new(0, 4, 2, 1.0, 1.0, [1.0, 1.0], 0.0).expect_err("zero elements in x");
        assert!(err.to_string().contains("n_elements_x"));
    }

    #[test]
    fn element_node_coordinates_span_the_domain() {
        let solver = Dg2d::new(4, 3, 2, 2.0, 3.0, [1.0, 1.0], 0.0).expect("valid solver");
        assert_eq!(solver.dims(), (4, 3));
        let first = solver.element_node_coordinates(0, 0);
        assert_eq!(first.len(), 9);
        assert!((first[0].0).abs() < 1e-15 && (first[0].1).abs() < 1e-15);
        assert!((first[1].0 - 0.25).abs() < 1e-15 && (first[1].1).abs() < 1e-15);
        assert!((first[3].0).abs() < 1e-15 && (first[3].1 - 0.5).abs() < 1e-15);
        assert!((first[8].0 - 0.5).abs() < 1e-15 && (first[8].1 - 1.0).abs() < 1e-15);
        let last = solver.element_node_coordinates(3, 2);
        assert!((last[0].0 - 1.5).abs() < 1e-15 && (last[0].1 - 2.0).abs() < 1e-15);
        assert!((last[8].0 - 2.0).abs() < 1e-15 && (last[8].1 - 3.0).abs() < 1e-15);
        assert_eq!(solver.nodal_coordinates(3, 2), last);
        assert_eq!(solver.node_coordinate(3, 2, 2, 2), last[8]);
        assert!(matches!(
            solver.try_element_node_coordinates(4, 0),
            Err(Dg2dError::InvalidInput(_))
        ));
        assert!(matches!(
            solver.try_element_node_coordinates(0, 3),
            Err(Dg2dError::InvalidInput(_))
        ));
    }

    #[test]
    fn stable_dt_combines_advective_and_diffusive_limits() {
        let adv = Dg2d::new(16, 16, 2, 1.0, 1.0, [1.0, 0.5], 0.0).expect("valid solver");
        let h = adv.element_width_x();
        // Advective: CFL * h / ((|a| + |b|) * (p + 1)^2), p = 2.
        let expected_adv = CFL * h / (1.5 * 9.0);
        assert!((adv.stable_dt(CFL) - expected_adv).abs() / expected_adv < 1e-14);
        assert!((adv.dt() - adv.stable_dt(CFL)).abs() < 1e-18);
        let diff = Dg2d::new(16, 16, 2, 1.0, 1.0, [1.0, 1.0], 0.1).expect("valid solver");
        // Diffusive: CFL * h^2 / (nu * (p + 1)^4), p = 2: (p+1)^4 = 81.
        let expected_diff = CFL * h * h / (0.1 * 81.0);
        assert!((diff.stable_dt(CFL) - expected_diff).abs() / expected_diff < 1e-14);
        println!(
            "stable_dt advective = {:.6e}, diffusive = {:.6e}",
            adv.stable_dt(CFL),
            expected_diff
        );
        assert!(diff.stable_dt(0.0).abs() < 1e-18);
        assert!(diff.stable_dt(-1.0).abs() < 1e-18);
        assert!(diff.stable_dt(f64::NAN).abs() < 1e-18);
        let stationary = Dg2d::new(4, 4, 2, 1.0, 1.0, [0.0, 0.0], 0.0).expect("valid solver");
        assert!(stationary.stable_dt(CFL).is_infinite());
    }

    #[test]
    fn diagonal_advection_one_period_ne12_p2() {
        let (solver, error) = advect_one_period(12, 2, [1.0, 1.0]);
        println!("diagonal advection (1,1) ne=12 p=2 t=1: L2 error = {error:.6e}");
        assert!((solver.time() - 1.0).abs() < 1e-9);
        assert!(error < 5e-3, "L2 error {error} not below 5e-3");
    }

    #[test]
    fn mixed_sign_advection_one_period_ne12_p2() {
        let (solver, error) = advect_one_period(12, 2, [-1.0, 1.0]);
        println!("mixed-sign advection (-1,1) ne=12 p=2 t=1: L2 error = {error:.6e}");
        assert!((solver.time() - 1.0).abs() < 1e-9);
        assert!(error < 5e-3, "L2 error {error} not below 5e-3");
    }

    #[test]
    fn diagonal_advection_convergence_ne6_12_24() {
        let mut errors = Vec::new();
        for n_elements in [6usize, 12, 24] {
            let (_, error) = advect_one_period(n_elements, 2, [1.0, 1.0]);
            println!("diagonal advection p=2 ne={n_elements} t=1: L2 error = {error:.6e}");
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
    fn pure_diffusion_decay_matches_analytic() {
        let nu = 0.05;
        let t_end = 0.5;
        let mut solver = Dg2d::new(12, 12, 2, 1.0, 1.0, [0.0, 0.0], nu).expect("valid solver");
        solver.set_initial(sine2);
        solver.run_until(t_end);
        let rate = nu * (TAU * TAU + TAU * TAU);
        let decay = (-rate * t_end).exp();
        let error = solver.l2_error(|x, y| decay * sine2(x, y));
        let expected_norm = decay * 0.5;
        let norm = l2_norm(&solver);
        let relative = (norm - expected_norm).abs() / expected_norm;
        println!(
            "pure diffusion ne=12 p=2 nu=0.05 t=0.5: norm = {norm:.6e}, analytic = {expected_norm:.6e}, relative amplitude error = {relative:.3e}, L2 error = {error:.6e}"
        );
        assert!((solver.time() - t_end).abs() < 1e-9);
        assert!(
            relative < 0.02,
            "relative amplitude error {relative} not below 2 percent"
        );
    }

    #[test]
    fn advection_diffusion_traveling_decaying_wave() {
        let nu = 0.02;
        let t_end = 0.25;
        let mut solver = Dg2d::new(16, 16, 2, 1.0, 1.0, [1.0, 1.0], nu).expect("valid solver");
        solver.set_initial(sine2);
        solver.run_until(t_end);
        let rate = nu * (TAU * TAU + TAU * TAU);
        let decay = (-rate * t_end).exp();
        let error =
            solver.l2_error(|x, y| decay * (TAU * (x - t_end)).sin() * (TAU * (y - t_end)).sin());
        println!("advection-diffusion ne=16 p=2 nu=0.02 t=0.25: L2 error = {error:.6e}");
        assert!((solver.time() - t_end).abs() < 1e-9);
        assert!(error < 1e-3, "L2 error {error} not below 1e-3");
    }

    #[test]
    fn total_integral_is_conserved() {
        let mut solver = Dg2d::new(12, 12, 2, 1.0, 1.0, [1.0, 0.5], 0.05).expect("valid solver");
        solver.set_initial(|x, y| 2.0 + sine2(x, y));
        let before = solver.total_integral();
        solver.run_until(0.4);
        let after = solver.total_integral();
        let relative = (after - before).abs() / before.abs();
        println!(
            "integral before = {before:.15}, after = {after:.15}, relative drift = {relative:.3e}"
        );
        assert!(relative < 1e-12, "relative drift {relative}");
    }

    #[test]
    fn constant_state_is_preserved() {
        // Mixed-sign velocity plus diffusion exercises both upwind
        // branches and every SIPG face term.
        let mut solver = Dg2d::new(8, 8, 3, 1.0, 1.0, [1.0, -0.5], 0.1).expect("valid solver");
        solver.set_initial(|_, _| 3.25);
        let dt = solver.dt();
        solver.run(200, dt);
        let max_deviation = solver
            .solution()
            .iter()
            .map(|&u| (u - 3.25).abs())
            .fold(0.0_f64, f64::max);
        println!("constant state max deviation after 200 steps = {max_deviation:.3e}");
        assert!(max_deviation < 1e-12, "deviation {max_deviation}");
        assert!((solver.total_integral() - 3.25).abs() < 1e-12);
    }

    #[test]
    fn zero_diffusivity_matches_advection_only() {
        let mut plain = Dg2d::new(12, 12, 2, 1.0, 1.0, [1.0, 1.0], 0.0).expect("valid solver");
        plain.set_initial(sine2);
        let mut zero_nu = Dg2d::new(12, 12, 2, 1.0, 1.0, [1.0, 1.0], 0.0)
            .expect("valid solver")
            .with_diffusivity(0.0)
            .expect("zero diffusivity is valid");
        zero_nu.set_initial(sine2);
        let dt = plain.dt();
        plain.run(120, dt);
        zero_nu.run(120, dt);
        assert_eq!(plain.solution(), zero_nu.solution());
        assert!((plain.time() - zero_nu.time()).abs() < 1e-18);
        assert!((plain.dt() - zero_nu.dt()).abs() < 1e-18);
        // And the nu = 0 path agrees with the analytic advection
        // solution over one diagonal period.
        let (_, error) = advect_one_period(12, 2, [1.0, 1.0]);
        println!("nu=0 advection-only ne=12 p=2 t=1: L2 error = {error:.6e}");
        assert!(error < 5e-3, "L2 error {error} not below 5e-3");
    }

    #[test]
    fn step_run_and_run_until_advance_time() {
        let mut solver = Dg2d::new(8, 8, 2, 1.0, 1.0, [1.0, 1.0], 0.0).expect("valid solver");
        solver.set_initial(sine2);
        let dt = solver.dt();
        solver.step(dt);
        assert!((solver.time() - dt).abs() < 1e-15);
        solver.run(10, dt);
        assert!((solver.time() - 11.0 * dt).abs() < 1e-12);
        solver.run_until(0.01);
        assert!((solver.time() - 0.01).abs() < 1e-12);
        solver.step_stable();
        assert!((solver.time() - 0.01 - dt).abs() < 1e-12);
    }
}
