//! Three-dimensional discontinuous Galerkin method for linear
//! advection-diffusion on rectangular elements.
//!
//! The equation is `u_t + a*u_x + b*u_y + c*u_z = nu*(u_xx + u_yy + u_zz)`
//! on the periodic box `[0, Lx] x [0, Ly] x [0, Lz]`, with velocity
//! `(a, b, c)` of either sign (or zero) and diffusivity `nu >= 0`.
//! The box is split into `nx * ny * nz` uniform elements of size
//! `hx = Lx / nx` by `hy = Ly / ny` by `hz = Lz / nz`. On every
//! element the solution is represented nodally on the tensor
//! product of one-dimensional Legendre-Gauss-Lobatto (LGL) node
//! sets: `(p + 1) x (p + 1) x (p + 1)` nodes for polynomial degree
//! `p` in `1..=3`. The LGL nodes include the element endpoints, so
//! face traces are nodal values on the face.
//!
//! Note on reuse: the LGL helpers in `dg.rs` (`legendre_and_derivative`,
//! `lgl_nodes_weights`, `differentiation_matrix`) are private to that
//! module, and the copies in `dg2d.rs` are likewise private there, so
//! they are not importable from here. The minimal LGL computation
//! (Legendre recurrence, Newton iteration for the interior nodes,
//! barycentric differentiation matrix) is therefore duplicated
//! locally below, following the same formulas as `dg.rs` /
//! `dg2d.rs` (mirroring how `dg2d.rs` duplicated them from `dg.rs`).
//!
//! Nodal values are stored element-major: the element
//! `(ex, ey, ez)` has linear element index
//! `((ez * ny + ey) * nx + ex)`, and within an element the local
//! node `(i, j, k)` (x, y, z indices) has local index
//! `((k * (p + 1) + j) * (p + 1) + i)`, i.e. x fastest, then y,
//! then z. See `Dg3d`.
//!
//! Time integration uses classical explicit RK4. The stable step
//! combines an advective limit (velocity sum over the smallest
//! element width, degree-plus-one squared in the denominator) with
//! a diffusive limit:
//!
//! ```text
//! h       = min(hx, hy, hz)
//! dt_adv  = CFL * h / ((|a| + |b| + |c|) * (p + 1)^2)  (velocity nonzero)
//! dt_diff = CFL * h^2 / (nu * (p + 1)^4)               (nu > 0)
//! dt      = min(dt_adv, dt_diff),  CFL = 0.1.
//! ```
//!
//! See `Dg3d::stable_dt`. With `CFL = 0.1` this is conservative for
//! RK4 with the nodal DG operator at the supported degrees.
//!
//! The semi-discrete scheme is the nodal weak form with a diagonal
//! (lumped) mass matrix from tensor-product LGL quadrature. On every
//! face the advection numerical flux is the upwind value, split by
//! the sign of the velocity component normal to that face (for an
//! x-face the sign of `a`, for a y-face the sign of `b`, for a
//! z-face the sign of `c`); periodicity wraps the fluxes and traces
//! at the domain ends. Diffusion uses the symmetric interior
//! penalty Galerkin (SIPG) form: a volume term
//! `nu * integral(grad phi . grad u)` on every element and, on every
//! face, the symmetrized average-flux terms together with a penalty
//! term with coefficient (per face orientation)
//!
//! ```text
//! tau_x = nu * sigma * p^2 / hx   on x-faces,
//! tau_y = nu * sigma * p^2 / hy   on y-faces,
//! tau_z = nu * sigma * p^2 / hz   on z-faces,
//! ```
//!
//! with the documented constant `DIFFUSION_PENALTY_SIGMA` (= 10) for
//! `sigma`, as in the one- and two-dimensional solvers. When
//! `nu == 0` every diffusion term is skipped, so the advection-only
//! path is used. For degree `p` and a smooth solution the advection
//! `L2` error is `O(h^(p+1))` (with RK4 contributing an `O(dt^4)`
//! term), and the SIPG discretization is likewise consistent of
//! high order. The scheme conserves the total integral on the
//! periodic domain (all face contributions telescope) and preserves
//! constant states.

use std::f64::consts::PI;
use std::fmt;

/// CFL number used for the explicit time step; see `Dg3d::stable_dt`.
pub const CFL: f64 = 0.1;

/// Penalty strength `sigma` in the SIPG diffusion penalties
/// `tau_x = nu * sigma * p^2 / hx`, `tau_y = nu * sigma * p^2 / hy` and
/// `tau_z = nu * sigma * p^2 / hz`. The value `10` is the documented
/// constant used here (matching `dg` and `dg2d`); it must be large
/// enough for the SIPG form to be coercive for the supported
/// degrees `1..=3`.
pub const DIFFUSION_PENALTY_SIGMA: f64 = 10.0;

/// Error returned by `Dg3d` construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dg3dError {
    /// An input (element counts, degree, domain lengths, velocity
    /// or diffusivity) is outside the supported range; the payload
    /// describes the problem.
    InvalidInput(String),
}

impl fmt::Display for Dg3dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dg3dError::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for Dg3dError {}

/// Evaluate the Legendre polynomial `P_n(x)` and its derivative by
/// the three-term recurrence. Duplicated from `dg.rs` / `dg2d.rs`
/// (private there).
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
/// Duplicated from `dg.rs` / `dg2d.rs` (private there).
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
/// Duplicated from `dg.rs` / `dg2d.rs` (private there).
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
/// `cfl * h_min / ((|a| + |b| + |c|) * (p + 1)^2)` (only when the
/// velocity is nonzero) and the diffusive limit
/// `cfl * h_min^2 / (nu * (p + 1)^4)` (only when `nu > 0`), where
/// `h_min = min(hx, hy, hz)`. Returns `0.0` for a non-positive or
/// non-finite `cfl`, and infinity for the stationary solver
/// (zero velocity and `nu == 0`).
fn stable_dt_for(h_min: f64, degree: usize, velocity: [f64; 3], nu: f64, cfl: f64) -> f64 {
    if !cfl.is_finite() || cfl <= 0.0 {
        return 0.0;
    }
    let p_plus_one = degree as f64 + 1.0;
    let speed_sum = velocity[0].abs() + velocity[1].abs() + velocity[2].abs();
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

/// Three-dimensional nodal DG solver for
/// `u_t + a*u_x + b*u_y + c*u_z = nu*(u_xx + u_yy + u_zz)` on the
/// periodic box `[0, Lx] x [0, Ly] x [0, Lz]`, with velocity
/// `(a, b, c)` of any sign and diffusivity `nu >= 0` (`nu = 0`: pure
/// advection; zero velocity with `nu > 0`: pure diffusion).
///
/// The solution is stored element-major with element index
/// `((ez * ny + ey) * nx + ex)` for element `(ex, ey, ez)`, then
/// local node `(i, j, k)` (x, y, z) at local index
/// `((k * (p + 1) + j) * (p + 1) + i)`, i.e. z slowest, then y,
/// then x fastest, where `n = p + 1` is the number of nodes per
/// direction.
#[derive(Debug, Clone)]
pub struct Dg3d {
    n_elements_x: usize,
    n_elements_y: usize,
    n_elements_z: usize,
    degree: usize,
    length_x: f64,
    length_y: f64,
    length_z: f64,
    velocity: [f64; 3],
    nu: f64,
    hx: f64,
    hy: f64,
    hz: f64,
    dt: f64,
    time: f64,
    nodes_ref: Vec<f64>,
    weights_ref: Vec<f64>,
    diff_matrix: Vec<f64>,
    solution: Vec<f64>,
}

impl Dg3d {
    /// Create a solver with `n_elements_x` by `n_elements_y` by
    /// `n_elements_z` uniform rectangular elements on
    /// `[0, length_x] x [0, length_y] x [0, length_z]`,
    /// tensor-product polynomial `degree` in `1..=3`, velocity
    /// `(a, b, c)` (each component finite, any sign or zero) and
    /// diffusivity `nu >= 0` given directly. This is the primary
    /// constructor API; `with_diffusivity` is also provided for
    /// parity with the one- and two-dimensional solvers.
    ///
    /// The stored step is `stable_dt(CFL)`. The solution starts at
    /// zero; call `set_initial` next. Zero velocity with `nu == 0`
    /// is stationary (infinite stable step, zero right-hand side).
    ///
    /// # Errors
    ///
    /// Returns `Dg3dError::InvalidInput` if an element count is
    /// zero, the degree is outside `1..=3`, a length is not positive
    /// and finite, a velocity component is not finite, or `nu` is
    /// negative or not finite.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_elements_x: usize,
        n_elements_y: usize,
        n_elements_z: usize,
        degree: usize,
        length_x: f64,
        length_y: f64,
        length_z: f64,
        velocity: [f64; 3],
        nu: f64,
    ) -> Result<Self, Dg3dError> {
        if n_elements_x == 0 {
            return Err(Dg3dError::InvalidInput(
                "n_elements_x must be at least 1".to_string(),
            ));
        }
        if n_elements_y == 0 {
            return Err(Dg3dError::InvalidInput(
                "n_elements_y must be at least 1".to_string(),
            ));
        }
        if n_elements_z == 0 {
            return Err(Dg3dError::InvalidInput(
                "n_elements_z must be at least 1".to_string(),
            ));
        }
        if !(1..=3).contains(&degree) {
            return Err(Dg3dError::InvalidInput(format!(
                "degree must be between 1 and 3, got {degree}"
            )));
        }
        if !length_x.is_finite() || length_x <= 0.0 {
            return Err(Dg3dError::InvalidInput(format!(
                "domain length_x must be positive and finite, got {length_x}"
            )));
        }
        if !length_y.is_finite() || length_y <= 0.0 {
            return Err(Dg3dError::InvalidInput(format!(
                "domain length_y must be positive and finite, got {length_y}"
            )));
        }
        if !length_z.is_finite() || length_z <= 0.0 {
            return Err(Dg3dError::InvalidInput(format!(
                "domain length_z must be positive and finite, got {length_z}"
            )));
        }
        if !velocity[0].is_finite() || !velocity[1].is_finite() || !velocity[2].is_finite() {
            return Err(Dg3dError::InvalidInput(format!(
                "velocity components must be finite, got {velocity:?}"
            )));
        }
        if !nu.is_finite() || nu < 0.0 {
            return Err(Dg3dError::InvalidInput(format!(
                "diffusivity nu must be finite and nonnegative, got {nu}"
            )));
        }
        let (nodes_ref, weights_ref) = lgl_nodes_weights(degree);
        let diff_matrix = differentiation_matrix(&nodes_ref);
        let hx = length_x / n_elements_x as f64;
        let hy = length_y / n_elements_y as f64;
        let hz = length_z / n_elements_z as f64;
        let dt = stable_dt_for(hx.min(hy).min(hz), degree, velocity, nu, CFL);
        let n_nodes = nodes_ref.len();
        Ok(Self {
            n_elements_x,
            n_elements_y,
            n_elements_z,
            degree,
            length_x,
            length_y,
            length_z,
            velocity,
            nu,
            hx,
            hy,
            hz,
            dt,
            time: 0.0,
            nodes_ref,
            weights_ref,
            diff_matrix,
            solution: vec![
                0.0;
                n_elements_x * n_elements_y * n_elements_z * n_nodes * n_nodes * n_nodes
            ],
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

    /// Number of elements in z.
    pub fn n_elements_z(&self) -> usize {
        self.n_elements_z
    }

    /// Element counts as `(nx, ny, nz)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.n_elements_x, self.n_elements_y, self.n_elements_z)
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
    /// `(degree + 1)^3`.
    pub fn nodes_per_element(&self) -> usize {
        let n = self.nodes_per_direction();
        n * n * n
    }

    /// Domain length in x; the domain is
    /// `[0, Lx] x [0, Ly] x [0, Lz]`.
    pub fn length_x(&self) -> f64 {
        self.length_x
    }

    /// Domain length in y.
    pub fn length_y(&self) -> f64 {
        self.length_y
    }

    /// Domain length in z.
    pub fn length_z(&self) -> f64 {
        self.length_z
    }

    /// Domain lengths as `[Lx, Ly, Lz]`.
    pub fn lengths(&self) -> [f64; 3] {
        [self.length_x, self.length_y, self.length_z]
    }

    /// Velocity `(a, b, c)` in
    /// `u_t + a*u_x + b*u_y + c*u_z = nu*Laplacian(u)`.
    pub fn velocity(&self) -> [f64; 3] {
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

    /// Element width in y, `hy = Ly / ny`.
    pub fn element_width_y(&self) -> f64 {
        self.hy
    }

    /// Element width in z, `hz = Lz / nz`.
    pub fn element_width_z(&self) -> f64 {
        self.hz
    }

    /// Element sizes as `(hx, hy, hz)`.
    pub fn element_widths(&self) -> (f64, f64, f64) {
        (self.hx, self.hy, self.hz)
    }

    /// Builder: set the diffusivity `nu` and return the solver, with
    /// its stored step updated to `stable_dt(CFL)`. With `nu = 0` the
    /// result is bitwise identical to an advection-only solver.
    ///
    /// # Errors
    ///
    /// Returns `Dg3dError::InvalidInput` if `nu` is negative or
    /// non-finite.
    pub fn with_diffusivity(mut self, nu: f64) -> Result<Self, Dg3dError> {
        if !nu.is_finite() || nu < 0.0 {
            return Err(Dg3dError::InvalidInput(format!(
                "diffusivity nu must be finite and nonnegative, got {nu}"
            )));
        }
        self.nu = nu;
        self.dt = self.stable_dt(CFL);
        Ok(self)
    }

    /// Combined explicit RK4 step-size restriction for the given
    /// `cfl` number: the minimum of the advective limit
    /// `cfl * h_min / ((|a| + |b| + |c|) * (p + 1)^2)` (only when the
    /// velocity is nonzero) and the diffusive limit
    /// `cfl * h_min^2 / (nu * (p + 1)^4)` (only when `nu > 0`), with
    /// `h_min = min(hx, hy, hz)` and `p` the degree. Returns `0.0` if
    /// `cfl` is not positive and finite, and infinity only for the
    /// stationary solver (zero velocity and `nu = 0`).
    pub fn stable_dt(&self, cfl: f64) -> f64 {
        stable_dt_for(
            self.hx.min(self.hy).min(self.hz),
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

    /// Physical z coordinate of node `k` in element layer `ez`.
    fn node_z(&self, ez: usize, k: usize) -> f64 {
        ez as f64 * self.hz + 0.5 * self.hz * (self.nodes_ref[k] + 1.0)
    }

    /// Physical coordinates of one node: node `i` in x, node `j` in
    /// y and node `k` in z of element `(ex, ey, ez)`.
    ///
    /// # Panics
    ///
    /// Panics if any index is out of range.
    pub fn node_coordinate(
        &self,
        ex: usize,
        ey: usize,
        ez: usize,
        i: usize,
        j: usize,
        k: usize,
    ) -> (f64, f64, f64) {
        assert!(
            ex < self.n_elements_x && ey < self.n_elements_y && ez < self.n_elements_z,
            "element index ({ex}, {ey}, {ez}) out of range for {} by {} by {} elements",
            self.n_elements_x,
            self.n_elements_y,
            self.n_elements_z
        );
        assert!(
            i < self.nodes_per_direction()
                && j < self.nodes_per_direction()
                && k < self.nodes_per_direction(),
            "node index ({i}, {j}, {k}) out of range for {} nodes per direction",
            self.nodes_per_direction()
        );
        (self.node_x(ex, i), self.node_y(ey, j), self.node_z(ez, k))
    }

    /// Physical coordinates of the nodes of element `(ex, ey, ez)`,
    /// in z-major, then y, then x order (the same order as storage):
    /// entry `((k * (p + 1) + j) * (p + 1) + i)` is node `(i, j, k)`.
    ///
    /// # Panics
    ///
    /// Panics if any element index is out of range; use
    /// `try_element_node_coordinates` for a checked variant.
    pub fn element_node_coordinates(
        &self,
        ex: usize,
        ey: usize,
        ez: usize,
    ) -> Vec<(f64, f64, f64)> {
        assert!(
            ex < self.n_elements_x && ey < self.n_elements_y && ez < self.n_elements_z,
            "element index ({ex}, {ey}, {ez}) out of range for {} by {} by {} elements",
            self.n_elements_x,
            self.n_elements_y,
            self.n_elements_z
        );
        let n = self.nodes_per_direction();
        let mut coords = Vec::with_capacity(n * n * n);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    coords.push((self.node_x(ex, i), self.node_y(ey, j), self.node_z(ez, k)));
                }
            }
        }
        coords
    }

    /// Checked variant of `element_node_coordinates`.
    pub fn try_element_node_coordinates(
        &self,
        ex: usize,
        ey: usize,
        ez: usize,
    ) -> Result<Vec<(f64, f64, f64)>, Dg3dError> {
        if ex >= self.n_elements_x || ey >= self.n_elements_y || ez >= self.n_elements_z {
            return Err(Dg3dError::InvalidInput(format!(
                "element index ({ex}, {ey}, {ez}) out of range for {} by {} by {} elements",
                self.n_elements_x, self.n_elements_y, self.n_elements_z
            )));
        }
        Ok(self.element_node_coordinates(ex, ey, ez))
    }

    /// Physical coordinates of the nodes of element `(ex, ey, ez)`
    /// (alias for `element_node_coordinates`).
    ///
    /// # Panics
    ///
    /// Panics if any element index is out of range.
    pub fn nodal_coordinates(&self, ex: usize, ey: usize, ez: usize) -> Vec<(f64, f64, f64)> {
        self.element_node_coordinates(ex, ey, ez)
    }

    /// Set the solution at every node from a closure of the physical
    /// coordinates `(x, y, z)`, and reset the simulation time to
    /// zero.
    pub fn set_initial<F>(&mut self, mut initial: F)
    where
        F: FnMut(f64, f64, f64) -> f64,
    {
        let n = self.nodes_per_direction();
        let nn = n * n * n;
        for ez in 0..self.n_elements_z {
            for ey in 0..self.n_elements_y {
                for ex in 0..self.n_elements_x {
                    let base = ((ez * self.n_elements_y + ey) * self.n_elements_x + ex) * nn;
                    for k in 0..n {
                        for j in 0..n {
                            for i in 0..n {
                                let x = self.node_x(ex, i);
                                let y = self.node_y(ey, j);
                                let z = self.node_z(ez, k);
                                self.solution[base + (k * n + j) * n + i] = initial(x, y, z);
                            }
                        }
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

    /// Total integral of the solution over the box, with the
    /// tensor-product physical LGL weights
    /// `(hx/2) w_i (hy/2) w_j (hz/2) w_k`.
    pub fn total_integral(&self) -> f64 {
        let n = self.nodes_per_direction();
        let nn = n * n * n;
        let mut total = 0.0;
        for e in 0..self.n_elements_x * self.n_elements_y * self.n_elements_z {
            let base = e * nn;
            for k in 0..n {
                for j in 0..n {
                    for i in 0..n {
                        total += 0.5
                            * self.hx
                            * self.weights_ref[i]
                            * 0.5
                            * self.hy
                            * self.weights_ref[j]
                            * 0.5
                            * self.hz
                            * self.weights_ref[k]
                            * self.solution[base + (k * n + j) * n + i];
                    }
                }
            }
        }
        total
    }

    /// `L2` error against an exact-solution closure of `(x, y, z)`,
    /// with the tensor-product nodal quadrature weights.
    pub fn l2_error<F>(&self, mut exact: F) -> f64
    where
        F: FnMut(f64, f64, f64) -> f64,
    {
        let n = self.nodes_per_direction();
        let nn = n * n * n;
        let mut sum = 0.0;
        for ez in 0..self.n_elements_z {
            for ey in 0..self.n_elements_y {
                for ex in 0..self.n_elements_x {
                    let base = ((ez * self.n_elements_y + ey) * self.n_elements_x + ex) * nn;
                    for k in 0..n {
                        for j in 0..n {
                            for i in 0..n {
                                let x = self.node_x(ex, i);
                                let y = self.node_y(ey, j);
                                let z = self.node_z(ez, k);
                                let diff =
                                    self.solution[base + (k * n + j) * n + i] - exact(x, y, z);
                                sum += 0.5
                                    * self.hx
                                    * self.weights_ref[i]
                                    * 0.5
                                    * self.hy
                                    * self.weights_ref[j]
                                    * 0.5
                                    * self.hz
                                    * self.weights_ref[k]
                                    * diff
                                    * diff;
                            }
                        }
                    }
                }
            }
        }
        sum.sqrt()
    }

    /// Semi-discrete right-hand side `du/dt` for a nodal state.
    ///
    /// Advection weak form on element `(ex, ey, ez)` with test
    /// function `l_i(xi) l_j(eta) l_k(zeta)` and lumped mass
    /// `W_ijk = (hx/2) w_i (hy/2) w_j (hz/2) w_k`: the volume
    /// contribution uses the transposed tensor form
    /// `sum_m w_m D[m][i] u_{i'=m,j,k}` in x (resp. y, z) and the
    /// face terms carry the upwind traces selected per face by the
    /// sign of `a` (x-faces), `b` (y-faces) or `c` (z-faces).
    /// Diffusion (only when `nu > 0`) adds `-A(u, phi_ijk) / W_ijk`,
    /// where `A` is the SIPG bilinear form: volume integrals
    /// `(hy*hz/(2*hx)) w_j w_k sum_m w_m D[m][i] (D_x u)` etc. with
    /// reference gradients `D_x u, D_y u, D_z u`, symmetrization
    /// terms with the averaged test gradients `(1/hx) D[p][i]` etc.
    /// times the jumps oriented minus-minus-plus along each axis,
    /// average physical fluxes `(ref_grad^- + ref_grad^+) / h`, and
    /// penalties `tau_x, tau_y, tau_z` with
    /// `DIFFUSION_PENALTY_SIGMA`. When `nu == 0` every diffusion term
    /// is skipped.
    fn rhs(&self, state: &[f64]) -> Vec<f64> {
        let n = self.nodes_per_direction();
        let nn = n * n * n;
        let p = n - 1;
        let nx = self.n_elements_x;
        let ny = self.n_elements_y;
        let nz = self.n_elements_z;
        let a = self.velocity[0];
        let b = self.velocity[1];
        let c = self.velocity[2];
        let has_diffusion = self.nu > 0.0;
        let mut grad_x: Vec<f64> = Vec::new();
        let mut grad_y: Vec<f64> = Vec::new();
        let mut grad_z: Vec<f64> = Vec::new();
        if has_diffusion {
            grad_x = vec![0.0; state.len()];
            grad_y = vec![0.0; state.len()];
            grad_z = vec![0.0; state.len()];
            for e in 0..nx * ny * nz {
                let base = e * nn;
                for k in 0..n {
                    for j in 0..n {
                        for l in 0..n {
                            let mut sum = 0.0;
                            for m in 0..n {
                                sum +=
                                    self.diff_matrix[l * n + m] * state[base + (k * n + j) * n + m];
                            }
                            grad_x[base + (k * n + j) * n + l] = sum;
                        }
                    }
                }
                for k in 0..n {
                    for l in 0..n {
                        for i in 0..n {
                            let mut sum = 0.0;
                            for m in 0..n {
                                sum +=
                                    self.diff_matrix[l * n + m] * state[base + (k * n + m) * n + i];
                            }
                            grad_y[base + (k * n + l) * n + i] = sum;
                        }
                    }
                }
                for l in 0..n {
                    for j in 0..n {
                        for i in 0..n {
                            let mut sum = 0.0;
                            for m in 0..n {
                                sum +=
                                    self.diff_matrix[l * n + m] * state[base + (m * n + j) * n + i];
                            }
                            grad_z[base + (l * n + j) * n + i] = sum;
                        }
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
        let tau_z = if has_diffusion {
            self.nu * DIFFUSION_PENALTY_SIGMA * degree_f * degree_f / self.hz
        } else {
            0.0
        };
        let mut out = vec![0.0; state.len()];
        for ez in 0..nz {
            let ez_p = if ez + 1 == nz { 0 } else { ez + 1 };
            let ez_m = if ez == 0 { nz - 1 } else { ez - 1 };
            for ey in 0..ny {
                let ey_p = if ey + 1 == ny { 0 } else { ey + 1 };
                let ey_m = if ey == 0 { ny - 1 } else { ey - 1 };
                for ex in 0..nx {
                    let ex_p = if ex + 1 == nx { 0 } else { ex + 1 };
                    let ex_m = if ex == 0 { nx - 1 } else { ex - 1 };
                    let base = ((ez * ny + ey) * nx + ex) * nn;
                    let base_r = ((ez * ny + ey) * nx + ex_p) * nn;
                    let base_l = ((ez * ny + ey) * nx + ex_m) * nn;
                    let base_t = ((ez * ny + ey_p) * nx + ex) * nn;
                    let base_b = ((ez * ny + ey_m) * nx + ex) * nn;
                    let base_f = ((ez_p * ny + ey) * nx + ex) * nn;
                    let base_bk = ((ez_m * ny + ey) * nx + ex) * nn;
                    // Upwind traces per face node (advection), selected
                    // by the sign of the normal velocity component.
                    // x-face arrays are indexed by (k, j), y-face arrays
                    // by (k, i) and z-face arrays by (j, i).
                    let mut up_left = [0.0; 16];
                    let mut up_right = [0.0; 16];
                    let mut up_bottom = [0.0; 16];
                    let mut up_top = [0.0; 16];
                    let mut up_back = [0.0; 16];
                    let mut up_front = [0.0; 16];
                    if a > 0.0 {
                        for k in 0..n {
                            for j in 0..n {
                                up_left[k * n + j] = state[base_l + (k * n + j) * n + p];
                                up_right[k * n + j] = state[base + (k * n + j) * n + p];
                            }
                        }
                    } else if a < 0.0 {
                        for k in 0..n {
                            for j in 0..n {
                                up_left[k * n + j] = state[base + (k * n + j) * n];
                                up_right[k * n + j] = state[base_r + (k * n + j) * n];
                            }
                        }
                    }
                    if b > 0.0 {
                        for k in 0..n {
                            for i in 0..n {
                                up_bottom[k * n + i] = state[base_b + (k * n + p) * n + i];
                                up_top[k * n + i] = state[base + (k * n + p) * n + i];
                            }
                        }
                    } else if b < 0.0 {
                        for k in 0..n {
                            for i in 0..n {
                                up_bottom[k * n + i] = state[base + (k * n) * n + i];
                                up_top[k * n + i] = state[base_t + (k * n) * n + i];
                            }
                        }
                    }
                    if c > 0.0 {
                        for j in 0..n {
                            for i in 0..n {
                                up_back[j * n + i] = state[base_bk + (p * n + j) * n + i];
                                up_front[j * n + i] = state[base + (p * n + j) * n + i];
                            }
                        }
                    } else if c < 0.0 {
                        for j in 0..n {
                            for i in 0..n {
                                up_back[j * n + i] = state[base + j * n + i];
                                up_front[j * n + i] = state[base_f + j * n + i];
                            }
                        }
                    }
                    // SIPG jumps (minus minus plus along each axis) and
                    // average physical gradients at the six faces.
                    let mut jump_right = [0.0; 16];
                    let mut jump_left = [0.0; 16];
                    let mut jump_top = [0.0; 16];
                    let mut jump_bottom = [0.0; 16];
                    let mut jump_front = [0.0; 16];
                    let mut jump_back = [0.0; 16];
                    let mut avg_gx_right = [0.0; 16];
                    let mut avg_gx_left = [0.0; 16];
                    let mut avg_gy_top = [0.0; 16];
                    let mut avg_gy_bottom = [0.0; 16];
                    let mut avg_gz_front = [0.0; 16];
                    let mut avg_gz_back = [0.0; 16];
                    if has_diffusion {
                        for k in 0..n {
                            for j in 0..n {
                                jump_right[k * n + j] = state[base + (k * n + j) * n + p]
                                    - state[base_r + (k * n + j) * n];
                                jump_left[k * n + j] = state[base_l + (k * n + j) * n + p]
                                    - state[base + (k * n + j) * n];
                                avg_gx_right[k * n + j] = (grad_x[base + (k * n + j) * n + p]
                                    + grad_x[base_r + (k * n + j) * n])
                                    / self.hx;
                                avg_gx_left[k * n + j] = (grad_x[base_l + (k * n + j) * n + p]
                                    + grad_x[base + (k * n + j) * n])
                                    / self.hx;
                            }
                        }
                        for k in 0..n {
                            for i in 0..n {
                                jump_top[k * n + i] = state[base + (k * n + p) * n + i]
                                    - state[base_t + (k * n) * n + i];
                                jump_bottom[k * n + i] = state[base_b + (k * n + p) * n + i]
                                    - state[base + (k * n) * n + i];
                                avg_gy_top[k * n + i] = (grad_y[base + (k * n + p) * n + i]
                                    + grad_y[base_t + (k * n) * n + i])
                                    / self.hy;
                                avg_gy_bottom[k * n + i] = (grad_y[base_b + (k * n + p) * n + i]
                                    + grad_y[base + (k * n) * n + i])
                                    / self.hy;
                            }
                        }
                        for j in 0..n {
                            for i in 0..n {
                                jump_front[j * n + i] =
                                    state[base + (p * n + j) * n + i] - state[base_f + j * n + i];
                                jump_back[j * n + i] =
                                    state[base_bk + (p * n + j) * n + i] - state[base + j * n + i];
                                avg_gz_front[j * n + i] = (grad_z[base + (p * n + j) * n + i]
                                    + grad_z[base_f + j * n + i])
                                    / self.hz;
                                avg_gz_back[j * n + i] = (grad_z[base_bk + (p * n + j) * n + i]
                                    + grad_z[base + j * n + i])
                                    / self.hz;
                            }
                        }
                    }
                    for k in 0..n {
                        for j in 0..n {
                            for i in 0..n {
                                let mut adv_vol_x = 0.0;
                                let mut adv_vol_y = 0.0;
                                let mut adv_vol_z = 0.0;
                                for m in 0..n {
                                    adv_vol_x += self.weights_ref[m]
                                        * self.diff_matrix[m * n + i]
                                        * state[base + (k * n + j) * n + m];
                                }
                                for m in 0..n {
                                    adv_vol_y += self.weights_ref[m]
                                        * self.diff_matrix[m * n + j]
                                        * state[base + (k * n + m) * n + i];
                                }
                                for m in 0..n {
                                    adv_vol_z += self.weights_ref[m]
                                        * self.diff_matrix[m * n + k]
                                        * state[base + (m * n + j) * n + i];
                                }
                                let face_x = (if i == 0 { up_left[k * n + j] } else { 0.0 })
                                    - (if i == p { up_right[k * n + j] } else { 0.0 });
                                let face_y = (if j == 0 { up_bottom[k * n + i] } else { 0.0 })
                                    - (if j == p { up_top[k * n + i] } else { 0.0 });
                                let face_z = (if k == 0 { up_back[j * n + i] } else { 0.0 })
                                    - (if k == p { up_front[j * n + i] } else { 0.0 });
                                let wx = 0.5 * self.hx * self.weights_ref[i];
                                let wy = 0.5 * self.hy * self.weights_ref[j];
                                let wz = 0.5 * self.hz * self.weights_ref[k];
                                let phys_weight = wx * wy * wz;
                                let face_weight_x = wy * wz;
                                let face_weight_y = wx * wz;
                                let face_weight_z = wx * wy;
                                let mut value = (a * face_weight_x * (adv_vol_x + face_x)
                                    + b * face_weight_y * (adv_vol_y + face_y)
                                    + c * face_weight_z * (adv_vol_z + face_z))
                                    / phys_weight;
                                if has_diffusion {
                                    let mut vol_x_ref = 0.0;
                                    let mut vol_y_ref = 0.0;
                                    let mut vol_z_ref = 0.0;
                                    for m in 0..n {
                                        vol_x_ref += self.weights_ref[m]
                                            * self.diff_matrix[m * n + i]
                                            * grad_x[base + (k * n + j) * n + m];
                                    }
                                    for m in 0..n {
                                        vol_y_ref += self.weights_ref[m]
                                            * self.diff_matrix[m * n + j]
                                            * grad_y[base + (k * n + m) * n + i];
                                    }
                                    for m in 0..n {
                                        vol_z_ref += self.weights_ref[m]
                                            * self.diff_matrix[m * n + k]
                                            * grad_z[base + (m * n + j) * n + i];
                                    }
                                    // Tensor-product quadrature: the
                                    // transverse weights from the
                                    // Kronecker deltas on the other
                                    // directions give the physical
                                    // volume integrals below.
                                    let vol_x = (self.hy * self.hz / (2.0 * self.hx))
                                        * self.weights_ref[j]
                                        * self.weights_ref[k]
                                        * vol_x_ref;
                                    let vol_y = (self.hx * self.hz / (2.0 * self.hy))
                                        * self.weights_ref[i]
                                        * self.weights_ref[k]
                                        * vol_y_ref;
                                    let vol_z = (self.hx * self.hy / (2.0 * self.hz))
                                        * self.weights_ref[i]
                                        * self.weights_ref[j]
                                        * vol_z_ref;
                                    let mut diffusion = -self.nu * (vol_x + vol_y + vol_z);
                                    diffusion += self.nu * face_weight_x / self.hx
                                        * (self.diff_matrix[p * n + i] * jump_right[k * n + j]
                                            + self.diff_matrix[i] * jump_left[k * n + j]);
                                    diffusion += self.nu * face_weight_y / self.hy
                                        * (self.diff_matrix[p * n + j] * jump_top[k * n + i]
                                            + self.diff_matrix[j] * jump_bottom[k * n + i]);
                                    diffusion += self.nu * face_weight_z / self.hz
                                        * (self.diff_matrix[p * n + k] * jump_front[j * n + i]
                                            + self.diff_matrix[k] * jump_back[j * n + i]);
                                    if i == p {
                                        diffusion += face_weight_x
                                            * (self.nu * avg_gx_right[k * n + j]
                                                - tau_x * jump_right[k * n + j]);
                                    }
                                    if i == 0 {
                                        diffusion += face_weight_x
                                            * (-self.nu * avg_gx_left[k * n + j]
                                                + tau_x * jump_left[k * n + j]);
                                    }
                                    if j == p {
                                        diffusion += face_weight_y
                                            * (self.nu * avg_gy_top[k * n + i]
                                                - tau_y * jump_top[k * n + i]);
                                    }
                                    if j == 0 {
                                        diffusion += face_weight_y
                                            * (-self.nu * avg_gy_bottom[k * n + i]
                                                + tau_y * jump_bottom[k * n + i]);
                                    }
                                    if k == p {
                                        diffusion += face_weight_z
                                            * (self.nu * avg_gz_front[j * n + i]
                                                - tau_z * jump_front[j * n + i]);
                                    }
                                    if k == 0 {
                                        diffusion += face_weight_z
                                            * (-self.nu * avg_gz_back[j * n + i]
                                                + tau_z * jump_back[j * n + i]);
                                    }
                                    value += diffusion / phys_weight;
                                }
                                out[base + (k * n + j) * n + i] = value;
                            }
                        }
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

    /// Sine product of period `1` in each direction on the unit cube.
    fn sine3(x: f64, y: f64, z: f64) -> f64 {
        (TAU * x).sin() * (TAU * y).sin() * (TAU * z).sin()
    }

    /// `L2` norm of the numerical solution.
    fn l2_norm(solver: &Dg3d) -> f64 {
        solver.l2_error(|_, _, _| 0.0)
    }

    /// Advect the sine product at integer velocity for `t = 1` on
    /// the unit cube (exact solution returns to the initial state
    /// for any integer velocity components) and return solver and
    /// error.
    fn advect_one_period(n_elements: usize, degree: usize, velocity: [f64; 3]) -> (Dg3d, f64) {
        let mut solver = Dg3d::new(
            n_elements, n_elements, n_elements, degree, 1.0, 1.0, 1.0, velocity, 0.0,
        )
        .expect("valid solver");
        solver.set_initial(sine3);
        solver.run_until(1.0);
        let error = solver.l2_error(sine3);
        (solver, error)
    }

    #[test]
    fn lgl_nodes_and_weights_are_correct() {
        for degree in 1..=3usize {
            let solver = Dg3d::new(2, 2, 2, degree, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0)
                .expect("valid solver");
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
        let p2 = Dg3d::new(1, 1, 1, 2, 1.0, 1.0, 1.0, [1.0, 0.0, 0.0], 0.0).expect("valid solver");
        assert!(p2.lgl_nodes()[1].abs() < 1e-14);
        assert!((p2.lgl_weights()[0] - 1.0 / 3.0).abs() < 1e-14);
        assert!((p2.lgl_weights()[1] - 4.0 / 3.0).abs() < 1e-14);
        let p3 = Dg3d::new(1, 1, 1, 3, 1.0, 1.0, 1.0, [1.0, 0.0, 0.0], 0.0).expect("valid solver");
        let interior = 1.0 / 5.0f64.sqrt();
        assert!((p3.lgl_nodes()[1] + interior).abs() < 1e-14);
        assert!((p3.lgl_nodes()[2] - interior).abs() < 1e-14);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(matches!(
            Dg3d::new(0, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 0, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 0, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 0, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 4, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, -1.0, 1.0, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, f64::NAN, [1.0, 1.0, 1.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [f64::INFINITY, 0.0, 0.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [0.0, f64::NAN, 0.0], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [0.0, 0.0, f64::INFINITY], 0.0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], -0.1),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], f64::NAN),
            Err(Dg3dError::InvalidInput(_))
        ));
        // Negative velocity components are valid (upwind split by sign).
        assert!(Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [-1.0, 0.5, -0.25], 0.0).is_ok());
        assert!(Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [0.0, 0.0, 0.0], 0.0).is_ok());
        let err = Dg3d::new(0, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0)
            .expect_err("zero elements in x");
        assert!(err.to_string().contains("n_elements_x"));
        let err = Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], -1.0)
            .expect_err("negative diffusivity");
        assert!(err.to_string().contains("diffusivity"));
        assert!(matches!(
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 0.0, 0.0], 0.0)
                .expect("valid solver")
                .with_diffusivity(-0.5),
            Err(Dg3dError::InvalidInput(_))
        ));
    }

    #[test]
    fn element_node_coordinates_span_the_domain() {
        let solver =
            Dg3d::new(4, 3, 2, 2, 2.0, 3.0, 4.0, [1.0, 1.0, 1.0], 0.0).expect("valid solver");
        assert_eq!(solver.dims(), (4, 3, 2));
        assert_eq!(solver.lengths(), [2.0, 3.0, 4.0]);
        assert_eq!(solver.element_widths(), (0.5, 1.0, 2.0));
        assert_eq!(solver.solution().len(), 4 * 3 * 2 * 27);
        let first = solver.element_node_coordinates(0, 0, 0);
        assert_eq!(first.len(), 27);
        assert!(
            (first[0].0).abs() < 1e-15 && (first[0].1).abs() < 1e-15 && (first[0].2).abs() < 1e-15
        );
        assert!(
            (first[1].0 - 0.25).abs() < 1e-15
                && (first[1].1).abs() < 1e-15
                && (first[1].2).abs() < 1e-15
        );
        assert!(
            (first[3].0).abs() < 1e-15
                && (first[3].1 - 0.5).abs() < 1e-15
                && (first[3].2).abs() < 1e-15
        );
        assert!(
            (first[9].0).abs() < 1e-15
                && (first[9].1).abs() < 1e-15
                && (first[9].2 - 1.0).abs() < 1e-15
        );
        assert!(
            (first[26].0 - 0.5).abs() < 1e-15
                && (first[26].1 - 1.0).abs() < 1e-15
                && (first[26].2 - 2.0).abs() < 1e-15
        );
        let last = solver.element_node_coordinates(3, 2, 1);
        assert!(
            (last[0].0 - 1.5).abs() < 1e-15
                && (last[0].1 - 2.0).abs() < 1e-15
                && (last[0].2 - 2.0).abs() < 1e-15
        );
        assert!(
            (last[26].0 - 2.0).abs() < 1e-15
                && (last[26].1 - 3.0).abs() < 1e-15
                && (last[26].2 - 4.0).abs() < 1e-15
        );
        assert_eq!(solver.nodal_coordinates(3, 2, 1), last);
        assert_eq!(solver.node_coordinate(3, 2, 1, 2, 2, 2), last[26]);
        assert!(matches!(
            solver.try_element_node_coordinates(4, 0, 0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            solver.try_element_node_coordinates(0, 3, 0),
            Err(Dg3dError::InvalidInput(_))
        ));
        assert!(matches!(
            solver.try_element_node_coordinates(0, 0, 2),
            Err(Dg3dError::InvalidInput(_))
        ));
    }

    #[test]
    fn stable_dt_combines_advective_and_diffusive_limits() {
        let adv =
            Dg3d::new(16, 16, 16, 2, 1.0, 1.0, 1.0, [1.0, 0.5, 0.25], 0.0).expect("valid solver");
        let h = adv.element_width_x();
        // Advective: CFL * h / ((|a| + |b| + |c|) * (p + 1)^2), p = 2.
        let expected_adv = CFL * h / (1.75 * 9.0);
        assert!((adv.stable_dt(CFL) - expected_adv).abs() / expected_adv < 1e-14);
        assert!((adv.dt() - adv.stable_dt(CFL)).abs() < 1e-18);
        let diff =
            Dg3d::new(16, 16, 16, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.1).expect("valid solver");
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
        let stationary =
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [0.0, 0.0, 0.0], 0.0).expect("valid solver");
        assert!(stationary.stable_dt(CFL).is_infinite());
        // Builder parity: with_diffusivity updates the stored step.
        let built = Dg3d::new(16, 16, 16, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.1)
            .expect("valid solver")
            .with_diffusivity(0.0)
            .expect("zero diffusivity is valid");
        assert!((built.dt() - built.stable_dt(CFL)).abs() < 1e-18);
        assert!(built.dt() > diff.dt());
    }

    #[test]
    fn mixed_sign_advection_one_period_ne4_p2() {
        let (solver, error) = advect_one_period(4, 2, [-1.0, 1.0, -1.0]);
        println!("mixed-sign advection (-1,1,-1) ne=4 p=2 t=1: L2 error = {error:.6e}");
        assert!((solver.time() - 1.0).abs() < 1e-9);
        assert!(error < 1e-1, "L2 error {error} not below 1e-1");
    }

    #[test]
    fn diagonal_advection_convergence_ne4_6_8() {
        // One-period (t=1) diagonal advection accuracy is asserted
        // at the finest mesh here: ne=6 measures 1.61e-2, while
        // ne=8 measures 6.32e-3 (< 1e-2).
        let mut errors = Vec::new();
        for n_elements in [4usize, 6, 8] {
            let (solver, error) = advect_one_period(n_elements, 2, [1.0, 1.0, 1.0]);
            assert!((solver.time() - 1.0).abs() < 1e-9);
            println!("diagonal advection p=2 ne={n_elements} t=1: L2 error = {error:.6e}");
            errors.push(error);
        }
        assert!(
            errors[2] < 1e-2,
            "ne=8 L2 error {} not below 1e-2",
            errors[2]
        );
        assert!(errors[0] > errors[1], "{errors:?}");
        assert!(errors[1] > errors[2], "{errors:?}");
        let ratio1 = errors[0] / errors[1];
        let ratio2 = errors[1] / errors[2];
        println!("refinement ratios: {ratio1:.3} and {ratio2:.3}");
        // For p=2 the L2 error is O(h^3), so the expected ratios
        // are (6/4)^3 = 3.375 and (8/6)^3 = 2.37; measured ratios
        // are 3.815 and 2.553, consistent with that order (the
        // second ratio cannot reach 3 at order 3 for a 6 -> 8
        // refinement).
        assert!(ratio1 > 3.0, "ratio {ratio1} not above 3");
        assert!(ratio2 > 2.0, "ratio {ratio2} not above 2");
        assert!(errors[0] / errors[2] > 5.0, "overall ratio too small");
    }

    #[test]
    fn pure_diffusion_decay_matches_analytic() {
        let nu = 0.05;
        let t_end = 0.3;
        let mut solver =
            Dg3d::new(6, 6, 6, 2, 1.0, 1.0, 1.0, [0.0, 0.0, 0.0], nu).expect("valid solver");
        solver.set_initial(sine3);
        solver.run_until(t_end);
        let rate = nu * (TAU * TAU + TAU * TAU + TAU * TAU);
        let decay = (-rate * t_end).exp();
        let error = solver.l2_error(|x, y, z| decay * sine3(x, y, z));
        let expected_norm = decay * 0.5f64.powf(1.5);
        let norm = l2_norm(&solver);
        let relative = (norm - expected_norm).abs() / expected_norm;
        println!(
            "pure diffusion ne=6 p=2 nu=0.05 t=0.3: norm = {norm:.6e}, analytic = {expected_norm:.6e}, relative amplitude error = {relative:.3e}, L2 error = {error:.6e}"
        );
        assert!((solver.time() - t_end).abs() < 1e-9);
        assert!(
            relative < 0.02,
            "relative amplitude error {relative} not below 2 percent"
        );
    }

    #[test]
    fn advection_diffusion_traveling_decaying_wave() {
        let nu = 0.05;
        let t_end = 0.25;
        let n_elements = 8usize;
        let mut solver = Dg3d::new(
            n_elements,
            n_elements,
            n_elements,
            2,
            1.0,
            1.0,
            1.0,
            [1.0, 1.0, 1.0],
            nu,
        )
        .expect("valid solver");
        solver.set_initial(sine3);
        solver.run_until(t_end);
        let rate = nu * (TAU * TAU + TAU * TAU + TAU * TAU);
        let decay = (-rate * t_end).exp();
        let t = t_end;
        let error = solver.l2_error(|x, y, z| {
            decay * (TAU * (x - t)).sin() * (TAU * (y - t)).sin() * (TAU * (z - t)).sin()
        });
        println!("advection-diffusion ne={n_elements} p=2 nu=0.05 t=0.25: L2 error = {error:.6e}");
        assert!((solver.time() - t_end).abs() < 1e-9);
        assert!(error < 1e-3, "L2 error {error} not below 1e-3");
    }

    #[test]
    fn total_integral_is_conserved() {
        let mut solver =
            Dg3d::new(6, 6, 6, 2, 1.0, 1.0, 1.0, [1.0, -0.5, 0.5], 0.05).expect("valid solver");
        solver.set_initial(|x, y, z| 2.0 + sine3(x, y, z));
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
        // branches and every SIPG face term in all three directions.
        let mut solver =
            Dg3d::new(4, 4, 4, 3, 1.0, 1.0, 1.0, [1.0, -0.5, 0.75], 0.1).expect("valid solver");
        solver.set_initial(|_, _, _| 3.25);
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
        let mut plain =
            Dg3d::new(6, 6, 6, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0).expect("valid solver");
        plain.set_initial(sine3);
        let mut zero_nu = Dg3d::new(6, 6, 6, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0)
            .expect("valid solver")
            .with_diffusivity(0.0)
            .expect("zero diffusivity is valid");
        zero_nu.set_initial(sine3);
        let dt = plain.dt();
        plain.run(120, dt);
        zero_nu.run(120, dt);
        assert_eq!(plain.solution(), zero_nu.solution());
        assert!((plain.time() - zero_nu.time()).abs() < 1e-18);
        assert!((plain.dt() - zero_nu.dt()).abs() < 1e-18);
    }

    #[test]
    fn step_run_and_run_until_advance_time() {
        let mut solver =
            Dg3d::new(4, 4, 4, 2, 1.0, 1.0, 1.0, [1.0, 1.0, 1.0], 0.0).expect("valid solver");
        solver.set_initial(sine3);
        let dt = solver.dt();
        solver.step(dt);
        assert!((solver.time() - dt).abs() < 1e-15);
        solver.run(10, dt);
        assert!((solver.time() - 11.0 * dt).abs() < 1e-12);
        solver.run_until(0.02);
        assert!((solver.time() - 0.02).abs() < 1e-12);
        solver.step_stable();
        assert!((solver.time() - 0.02 - dt).abs() < 1e-12);
    }
}
