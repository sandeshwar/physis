//! Two-dimensional periodic isotropic linear elasticity on a Cartesian grid.
//!
//! Displacement `u` has two components per node and the velocity `v` is its
//! time derivative. Nodes are ordered x-fastest (`index = j * nx + i`) at
//! coordinates `(i * dx, j * dy)`, and every neighbour lookup wraps
//! periodically. Strain is the symmetric gradient of `u` by central
//! differences, stress is `sigma = lambda * tr(eps) * I + 2 * mu * eps`, and
//! acceleration is the central-difference divergence of stress divided by
//! `rho`. Time stepping is velocity Verlet (half-kick, drift, kick).
//!
//! Composing a central gradient with a central divergence gives a wide
//! (`2 * dx`) stencil for the second derivatives; this is the scheme
//! specified here and the tests measure its wave dispersion.
//!
//! Thermoelasticity is supported by holding a per-node temperature field
//! fixed during mechanical stepping: the elastic strain is
//! `eps - alpha * (T - T_ref) * I`, so a uniform temperature rise under
//! zero (periodic) displacement gives the hydrostatic compressive stress
//! `-2 * (lambda + mu) * alpha * (T - T_ref)` on the diagonal. The
//! temperature is never evolved by [`Elasticity2d::step`]; a caller
//! composing coupled evolution may call [`Elasticity2d::set_temperature`]
//! between steps. With the default `alpha = 0` the thermal term is
//! skipped entirely and results are bitwise identical to plain elasticity.
//!
//! General two-dimensional anisotropy is supported by setting a Voigt
//! stiffness matrix `C` (see [`Elasticity2d::set_stiffness_matrix`]):
//! stress is then `C * [eps_xx, eps_yy, gamma_xy]` with engineering
//! shear `gamma_xy = 2 * eps_xy`, applied to the elastic strain. The
//! isotropic part `(C12, C66)` of `C` is evaluated with the original
//! formula above and only the anisotropic remainder is added, so an
//! isotropic `C` reconstructed from `lambda`/`mu` reproduces the plain
//! isotropic stress bitwise.

/// Error returned when a Voigt stiffness matrix is rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    /// The matrix is asymmetric, non-finite, or not positive definite
    /// (a leading principal minor is not positive, by Sylvester's
    /// criterion for a symmetric matrix).
    InvalidStiffness(String),
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidStiffness(reason) => {
                write!(f, "invalid stiffness matrix: {reason}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

/// Voigt stiffness matrix for the packed order
/// `[C11, C22, C12, C66, C16, C26]` (strain vector
/// `[eps_xx, eps_yy, gamma_xy]`, `gamma_xy = 2 * eps_xy`).
pub fn voigt_stiffness_matrix(packed: &[f64; 6]) -> [[f64; 3]; 3] {
    let [c11, c22, c12, c66, c16, c26] = *packed;
    [[c11, c12, c16], [c12, c22, c26], [c16, c26, c66]]
}

/// Packed `[C11, C22, C12, C66, C16, C26]` form of a Voigt stiffness
/// matrix (the inverse of [`voigt_stiffness_matrix`]).
pub fn packed_voigt_stiffness(c: &[[f64; 3]; 3]) -> [f64; 6] {
    [c[0][0], c[1][1], c[0][1], c[2][2], c[0][2], c[1][2]]
}

/// Validate a Voigt stiffness matrix: finite, symmetric, and positive
/// definite. Positive definiteness is Sylvester's criterion for a
/// symmetric `3x3` matrix: the leading principal minors
/// `C11`, `C11*C22 - C12^2`, and `det(C)` must all be positive.
pub fn validate_stiffness_matrix(c: &[[f64; 3]; 3]) -> Result<(), TensorError> {
    let invalid = |reason: &str| Err(TensorError::InvalidStiffness(reason.to_owned()));
    if c.iter().flatten().any(|v| !v.is_finite()) {
        return invalid("entries must be finite");
    }
    if c[0][1] != c[1][0] || c[0][2] != c[2][0] || c[1][2] != c[2][1] {
        return invalid("matrix must be symmetric");
    }
    let minor1 = c[0][0];
    let minor2 = c[0][0] * c[1][1] - c[0][1] * c[0][1];
    let det = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[1][2])
        - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
        + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
    // A non-finite (overflowed) minor can never be a positive minor.
    if !(minor1 > 0.0 && minor2 > 0.0 && det > 0.0) {
        return invalid(
            "matrix must be positive definite (leading principal minors must be positive)",
        );
    }
    Ok(())
}

/// Periodic isotropic linear elasticity in two dimensions, optionally
/// with a general anisotropic Voigt stiffness matrix (see
/// [`Elasticity2d::set_stiffness_matrix`]).
#[derive(Clone, Debug)]
pub struct Elasticity2d {
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    rho: f64,
    lambda: f64,
    mu: f64,
    u: Vec<[f64; 2]>,
    v: Vec<[f64; 2]>,
    alpha: f64,
    t_ref: f64,
    temperature: Vec<f64>,
    stiffness: Option<[[f64; 3]; 3]>,
}

impl Elasticity2d {
    /// Create a grid with `nx` by `ny` nodes, spacings `dx` and `dy`,
    /// density `rho` and Lame parameters `lambda` and `mu`, at rest with
    /// zero displacement. Panics if `nx` or `ny` is zero.
    pub fn new(nx: usize, ny: usize, dx: f64, dy: f64, rho: f64, lambda: f64, mu: f64) -> Self {
        assert!(
            nx > 0 && ny > 0,
            "grid must have at least one node per axis"
        );
        Self {
            nx,
            ny,
            dx,
            dy,
            rho,
            lambda,
            mu,
            u: vec![[0.0, 0.0]; nx * ny],
            v: vec![[0.0, 0.0]; nx * ny],
            alpha: 0.0,
            t_ref: 0.0,
            temperature: vec![0.0; nx * ny],
            stiffness: None,
        }
    }

    /// Set the per-node temperature field (one value per node, x-fastest,
    /// same units as the reference temperature). The field is held fixed
    /// by [`Elasticity2d::step`]; update it between steps to compose a
    /// coupled thermal evolution. Panics if `temp.len() != nx * ny`.
    pub fn set_temperature(&mut self, temp: &[f64]) {
        assert_eq!(
            temp.len(),
            self.nx * self.ny,
            "temperature must have one value per node (nx * ny)"
        );
        self.temperature.copy_from_slice(temp);
    }

    /// Set the free thermal expansion within the plane `alpha` (1/K) and the
    /// stress-free reference temperature `t_ref` (same units as the values
    /// passed to [`Elasticity2d::set_temperature`]). The default
    /// `alpha = 0` disables the thermal strain exactly.
    ///
    /// In plane stress, where `lambda` is the plane-stress constant
    /// `2 * lambda * mu / (lambda + 2 * mu)`, this is the expansion
    /// coefficient of the material. In plane strain, where `lambda` is the
    /// ordinary Lame constant, the blocked expansion out of the plane adds to
    /// it: pass `(1 + nu)` times the coefficient, with
    /// `nu = lambda / (2 * (lambda + mu))`. A fully constrained sheet then
    /// carries `-(3 * lambda + 2 * mu) * alpha * (T - T_ref)`.
    pub fn set_thermal_expansion(&mut self, alpha: f64, t_ref: f64) {
        self.alpha = alpha;
        self.t_ref = t_ref;
    }

    /// Per-node temperatures in x-fastest order (all zero until set).
    pub fn temperature(&self) -> &[f64] {
        &self.temperature
    }

    /// Free thermal expansion within the plane in 1/K (0 by default).
    pub fn thermal_expansion(&self) -> f64 {
        self.alpha
    }

    /// Stress-free reference temperature paired with `alpha`.
    pub fn reference_temperature(&self) -> f64 {
        self.t_ref
    }

    /// Set a general anisotropic Voigt stiffness matrix `C`, replacing
    /// the isotropic `lambda`/`mu` stress law by
    /// `sigma_voigt = C * [eps_xx, eps_yy, gamma_xy]` with
    /// `gamma_xy = 2 * eps_xy`, applied to the elastic strain (the
    /// thermal correction, when `alpha != 0`, is subtracted from the
    /// normal strains first, exactly as in the isotropic law). The
    /// matrix must be finite, symmetric, and positive definite
    /// ([`validate_stiffness_matrix`]); on error the previously set
    /// law is left unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidStiffness`] if `c` is asymmetric,
    /// non-finite, or not positive definite.
    pub fn set_stiffness_matrix(&mut self, c: &[[f64; 3]; 3]) -> Result<(), TensorError> {
        validate_stiffness_matrix(c)?;
        self.stiffness = Some(*c);
        Ok(())
    }

    /// Builder-style counterpart of [`Elasticity2d::set_stiffness_matrix`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidStiffness`] if `c` is asymmetric,
    /// non-finite, or not positive definite.
    pub fn with_stiffness_matrix(mut self, c: &[[f64; 3]; 3]) -> Result<Self, TensorError> {
        self.set_stiffness_matrix(c)?;
        Ok(self)
    }

    /// The anisotropic Voigt stiffness matrix, when one has been set
    /// (`None` means the isotropic `lambda`/`mu` law applies).
    pub fn stiffness_matrix(&self) -> Option<[[f64; 3]; 3]> {
        self.stiffness
    }

    /// Replace the displacement by `f(x, y)` evaluated at the node
    /// coordinates `x = i * dx`, `y = j * dy`. The velocity is unchanged.
    pub fn set_displacement(&mut self, f: impl Fn(f64, f64) -> [f64; 2]) {
        for j in 0..self.ny {
            for i in 0..self.nx {
                let idx = self.index(i, j);
                self.u[idx] = f(i as f64 * self.dx, j as f64 * self.dy);
            }
        }
    }

    /// Replace the displacement by per-node values in x-fastest order
    /// (the carry-over counterpart of [`displacement`], for seeding a
    /// simulator from a previously produced state). The velocity is
    /// unchanged. Panics if `u.len() != nx * ny`.
    pub fn set_displacement_values(&mut self, u: &[[f64; 2]]) {
        assert_eq!(
            u.len(),
            self.nx * self.ny,
            "displacement must have one value per node (nx * ny)"
        );
        self.u.copy_from_slice(u);
    }

    /// Replace the velocity by per-node values in x-fastest order
    /// (the carry-over counterpart of [`velocity`], for seeding a
    /// simulator from a previously produced state without altering
    /// the displacement). Panics if `v.len() != nx * ny`.
    pub fn set_velocity_values(&mut self, v: &[[f64; 2]]) {
        assert_eq!(
            v.len(),
            self.nx * self.ny,
            "velocity must have one value per node (nx * ny)"
        );
        self.v.copy_from_slice(v);
    }

    /// Displacements in x-fastest order.
    pub fn displacement(&self) -> &[[f64; 2]] {
        &self.u
    }

    /// Velocities in x-fastest order.
    pub fn velocity(&self) -> &[[f64; 2]] {
        &self.v
    }

    /// Number of nodes along x.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of nodes along y.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Flat index of node `(i, j)`, wrapping periodically in both axes.
    fn index(&self, i: usize, j: usize) -> usize {
        (j % self.ny) * self.nx + (i % self.nx)
    }

    /// Small-strain tensor `eps = sym(grad u)` at node `(i, j)`, by
    /// periodic central differences. Indices wrap modulo the grid size.
    pub fn strain(&self, i: usize, j: usize) -> [[f64; 2]; 2] {
        let i = i % self.nx;
        let j = j % self.ny;
        let ip = (i + 1) % self.nx;
        let im = (i + self.nx - 1) % self.nx;
        let jp = (j + 1) % self.ny;
        let jm = (j + self.ny - 1) % self.ny;
        let dudx = [
            (self.u[self.index(ip, j)][0] - self.u[self.index(im, j)][0]) / (2.0 * self.dx),
            (self.u[self.index(ip, j)][1] - self.u[self.index(im, j)][1]) / (2.0 * self.dx),
        ];
        let dudy = [
            (self.u[self.index(i, jp)][0] - self.u[self.index(i, jm)][0]) / (2.0 * self.dy),
            (self.u[self.index(i, jp)][1] - self.u[self.index(i, jm)][1]) / (2.0 * self.dy),
        ];
        let exy = 0.5 * (dudy[0] + dudx[1]);
        [[dudx[0], exy], [exy, dudy[1]]]
    }

    /// Stress at node `(i, j)`. Without a stiffness matrix this is
    /// `sigma = lambda * tr(eps_el) * I + 2 * mu * eps_el`; with one
    /// (see [`Elasticity2d::set_stiffness_matrix`]) it is the Voigt
    /// product `C * [eps_xx, eps_yy, gamma_xy]`,
    /// `gamma_xy = 2 * eps_xy`, in both cases applied to the elastic
    /// strain `eps_el = eps - alpha * (T - T_ref) * I`
    /// (`eps = sym(grad u)` as returned by [`Elasticity2d::strain`]).
    /// Indices wrap modulo the grid size. When `alpha = 0` the thermal
    /// correction is skipped, preserving the plain-elasticity
    /// arithmetic (and rounding) exactly.
    ///
    /// The Voigt product is evaluated as its isotropic part
    /// `(lambda, mu) = (C12, C66)` under the original formula, plus
    /// the anisotropic remainder
    /// (`C11 - C12 - 2*C66`, `C22 - C12 - 2*C66`, `C16`, `C26`);
    /// a zero remainder is not added, so an isotropic `C` reconstructed
    /// from `lambda`/`mu` reproduces the isotropic stress bitwise.
    pub fn stress(&self, i: usize, j: usize) -> [[f64; 2]; 2] {
        let eps = self.strain(i, j);
        let thermal = if self.alpha == 0.0 {
            0.0
        } else {
            self.alpha * (self.temperature[self.index(i, j)] - self.t_ref)
        };
        let exx = eps[0][0] - thermal;
        let eyy = eps[1][1] - thermal;
        let trace = exx + eyy;
        if let Some(c) = self.stiffness {
            let gamma_xy = 2.0 * eps[0][1];
            let (lambda, mu) = (c[0][1], c[2][2]);
            let mut sxx = lambda * trace + 2.0 * mu * exx;
            let mut syy = lambda * trace + 2.0 * mu * eyy;
            let mut sxy = 2.0 * mu * eps[0][1];
            let corr_xx = (c[0][0] - (lambda + 2.0 * mu)) * exx + c[0][2] * gamma_xy;
            let corr_yy = (c[1][1] - (lambda + 2.0 * mu)) * eyy + c[1][2] * gamma_xy;
            let corr_xy = c[0][2] * exx + c[1][2] * eyy;
            if corr_xx != 0.0 {
                sxx += corr_xx;
            }
            if corr_yy != 0.0 {
                syy += corr_yy;
            }
            if corr_xy != 0.0 {
                sxy += corr_xy;
            }
            return [[sxx, sxy], [sxy, syy]];
        }
        [
            [
                self.lambda * trace + 2.0 * self.mu * exx,
                2.0 * self.mu * eps[0][1],
            ],
            [
                2.0 * self.mu * eps[1][0],
                self.lambda * trace + 2.0 * self.mu * eyy,
            ],
        ]
    }

    /// Acceleration `div(sigma) / rho` at every node, in x-fastest order,
    /// by periodic central differences of the stress field.
    pub fn acceleration(&self) -> Vec<[f64; 2]> {
        let mut sigma = Vec::with_capacity(self.nx * self.ny);
        for j in 0..self.ny {
            for i in 0..self.nx {
                sigma.push(self.stress(i, j));
            }
        }
        let mut acc = Vec::with_capacity(self.nx * self.ny);
        for j in 0..self.ny {
            for i in 0..self.nx {
                let i = i % self.nx;
                let j = j % self.ny;
                let ip = (i + 1) % self.nx;
                let im = (i + self.nx - 1) % self.nx;
                let jp = (j + 1) % self.ny;
                let jm = (j + self.ny - 1) % self.ny;
                let sxp = sigma[self.index(ip, j)];
                let sxm = sigma[self.index(im, j)];
                let sjp = sigma[self.index(i, jp)];
                let sjm = sigma[self.index(i, jm)];
                acc.push([
                    ((sxp[0][0] - sxm[0][0]) / (2.0 * self.dx)
                        + (sjp[0][1] - sjm[0][1]) / (2.0 * self.dy))
                        / self.rho,
                    ((sxp[1][0] - sxm[1][0]) / (2.0 * self.dx)
                        + (sjp[1][1] - sjm[1][1]) / (2.0 * self.dy))
                        / self.rho,
                ]);
            }
        }
        acc
    }

    /// Advance one velocity-Verlet step of size `dt`: half-kick with the
    /// acceleration at the current displacement, drift, then a half-kick
    /// with the acceleration at the new displacement.
    pub fn step(&mut self, dt: f64) {
        let a0 = self.acceleration();
        for ((vel, disp), acc) in self.v.iter_mut().zip(self.u.iter_mut()).zip(a0.iter()) {
            vel[0] += 0.5 * dt * acc[0];
            vel[1] += 0.5 * dt * acc[1];
            disp[0] += dt * vel[0];
            disp[1] += dt * vel[1];
        }
        let a1 = self.acceleration();
        for (vel, acc) in self.v.iter_mut().zip(a1.iter()) {
            vel[0] += 0.5 * dt * acc[0];
            vel[1] += 0.5 * dt * acc[1];
        }
    }

    /// Total momentum `rho * dx * dy * sum(v)`, the discrete integral of
    /// `rho * v` over the periodic cell.
    pub fn total_momentum(&self) -> [f64; 2] {
        let sum = self
            .v
            .iter()
            .fold([0.0, 0.0], |acc, vel| [acc[0] + vel[0], acc[1] + vel[1]]);
        let scale = self.rho * self.dx * self.dy;
        [scale * sum[0], scale * sum[1]]
    }

    /// Courant limit `0.5 * min(dx, dy) / sqrt((lambda + 2 * mu) / rho)`,
    /// based on the longitudinal wave speed. With an anisotropic
    /// stiffness matrix the longitudinal modulus is
    /// `max(C11, C22, C66)` (equal to `lambda + 2 * mu` for an isotropic
    /// matrix), keeping the estimate finite for every positive
    /// definite `C`.
    pub fn stable_dt(&self) -> f64 {
        let longitudinal = match self.stiffness {
            // `C66` sets the shear speed, which can be the fastest one.
            Some(c) => c[0][0].max(c[1][1]).max(c[2][2]),
            None => self.lambda + 2.0 * self.mu,
        };
        0.5 * self.dx.min(self.dy) / (longitudinal / self.rho).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::{Elasticity2d, TensorError, packed_voigt_stiffness, voigt_stiffness_matrix};
    use std::f64::consts::TAU;

    #[test]
    fn rigid_translation_has_zero_strain_stress_and_acceleration() {
        let mut sim = Elasticity2d::new(8, 6, 0.125, 0.2, 2.0, 1.3, 0.7);
        sim.set_displacement(|_, _| [0.3, -0.2]);
        let (nx, ny) = (sim.nx(), sim.ny());
        for (idx, _) in sim.displacement().iter().enumerate() {
            let (i, j) = (idx % nx, idx / nx);
            assert!(j < ny);
            let eps = sim.strain(i, j);
            let sigma = sim.stress(i, j);
            for row in eps.iter().chain(sigma.iter()) {
                for &value in row {
                    assert!(value.abs() < 1e-14, "nonzero rigid response {value}");
                }
            }
        }
        for acc in sim.acceleration() {
            assert!(acc[0].abs() < 1e-14 && acc[1].abs() < 1e-14);
        }
    }

    #[test]
    fn stable_dt_matches_cfl_formula() {
        // min(dx, dy) = dy = 0.05; c = sqrt((1 + 2*3) / 2) = sqrt(3.5).
        let sim = Elasticity2d::new(4, 4, 0.1, 0.05, 2.0, 1.0, 3.0);
        let expected = 0.5 * 0.05 / 3.5f64.sqrt();
        assert!((sim.stable_dt() - expected).abs() < 1e-15);
    }

    /// Period of the transverse standing mode measured from sign changes
    /// of one nodal displacement sampled every step. The shear wave with
    /// speed sqrt(mu / rho) varying in x and uniform in y is polarised in
    /// y, `u_y = A sin(2 pi x)` (a mode `u_x(x)` would be longitudinal
    /// with speed sqrt((lambda + 2 mu) / rho)). Successive zero crossings
    /// of a sinusoid are half a period apart.
    fn shear_period(nx: usize) -> f64 {
        let length = 1.0;
        let amplitude = 0.01;
        let wave_number = TAU / length;
        let mut sim = Elasticity2d::new(nx, 4, length / nx as f64, 0.25, 1.0, 0.0, 1.0);
        sim.set_displacement(|x, _| [0.0, amplitude * (wave_number * x).sin()]);
        let node = sim.index(nx / 4, 0);
        let dt = sim.stable_dt() * 0.2;
        let mut crossings = Vec::new();
        let mut time = 0.0;
        let mut prev_time = 0.0;
        let mut prev = sim.displacement()[node][1];
        while time < 3.0 {
            let h = dt.min(3.0 - time);
            sim.step(h);
            time += h;
            let cur = sim.displacement()[node][1];
            if (prev > 0.0 && cur <= 0.0) || (prev < 0.0 && cur >= 0.0) {
                let frac = prev / (prev - cur);
                crossings.push(prev_time + frac * (time - prev_time));
            }
            prev = cur;
            prev_time = time;
        }
        assert!(crossings.len() >= 4, "only {} crossings", crossings.len());
        let intervals = (crossings.len() - 1) as f64;
        2.0 * (crossings[crossings.len() - 1] - crossings[0]) / intervals
    }

    #[test]
    fn shear_wave_period_converges_under_refinement() {
        let analytic = 1.0; // L / c_s with L = 1 and c_s = sqrt(mu / rho) = 1.
        let mut errors = Vec::new();
        for nx in [16_usize, 32, 64] {
            let period = shear_period(nx);
            let error = (period - analytic).abs() / analytic;
            eprintln!("nx={nx} period={period:.9} relative_error={error:.6}");
            errors.push(error);
        }
        assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
        assert!(errors[2] < 0.02, "finest error {}", errors[2]);
    }

    #[test]
    fn total_momentum_is_conserved() {
        let mut sim = Elasticity2d::new(16, 12, 1.0 / 16.0, 1.0 / 12.0, 1.5, 1.0, 2.0);
        sim.set_displacement(|x, y| {
            [
                0.07 * (TAU * x).sin() * (TAU * y).cos() + 0.03 * (TAU * (x + y)).sin(),
                0.05 * (TAU * y).sin() - 0.02 * (TAU * (2.0 * x - y)).cos(),
            ]
        });
        let initial = sim.total_momentum();
        let dt = sim.stable_dt() * 0.25;
        for _ in 0..200 {
            sim.step(dt);
        }
        let drift = sim
            .total_momentum()
            .iter()
            .zip(initial.iter())
            .map(|(p, p0)| (p - p0).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("momentum drift after 200 steps: {drift:.3e}");
        assert!(drift < 1e-10, "momentum drift {drift}");
    }

    #[test]
    fn uniform_temperature_rise_gives_hydrostatic_compressive_stress() {
        // Zero displacement on the periodic grid: eps = 0, so the elastic
        // strain is -alpha * dT * I and tr(eps_el) = -2 * alpha * dT, hence
        // sigma_ii = lambda * (-2 a dT) + 2 mu * (-a dT) = -2 (lambda + mu) a dT.
        let (lambda, mu, alpha, t_ref, temp) = (1e11, 5e10, 12e-6, 293.15, 313.15);
        let mut sim = Elasticity2d::new(4, 4, 0.25, 0.25, 7800.0, lambda, mu);
        sim.set_thermal_expansion(alpha, t_ref);
        sim.set_temperature(&[temp; 16]);
        let expected = -2.0 * (lambda + mu) * alpha * (temp - t_ref);
        for j in 0..4 {
            for i in 0..4 {
                // Mechanical strain itself is unchanged (zero displacement).
                assert_eq!(sim.strain(i, j), [[0.0, 0.0], [0.0, 0.0]]);
                let sigma = sim.stress(i, j);
                assert!((sigma[0][0] - expected).abs() < 1e-6, "{}", sigma[0][0]);
                assert!((sigma[1][1] - expected).abs() < 1e-6, "{}", sigma[1][1]);
                assert_eq!(sigma[0][1], 0.0);
                assert_eq!(sigma[1][0], 0.0);
            }
        }
        // Uniform stress has zero divergence: no acceleration, so the
        // constrained state is stationary under stepping.
        for _ in 0..3 {
            sim.step(0.001);
        }
        assert!(sim.displacement().iter().all(|u| *u == [0.0, 0.0]));
        assert!(sim.velocity().iter().all(|v| *v == [0.0, 0.0]));
        assert_eq!(sim.temperature(), &[temp; 16]);
    }

    #[test]
    fn zero_alpha_reproduces_plain_elasticity_bitwise() {
        let mut plain = Elasticity2d::new(8, 6, 0.125, 0.2, 2.0, 1.3, 0.7);
        plain.set_displacement(|x, y| [0.07 * (TAU * x).sin(), 0.05 * (TAU * y).cos()]);
        let mut thermo = plain.clone();
        // A varying temperature with alpha explicitly zero (and a nonzero
        // reference) must not perturb a single rounding.
        thermo.set_thermal_expansion(0.0, 999.0);
        thermo.set_temperature(&(0..48).map(f64::from).collect::<Vec<_>>());
        for j in 0..6 {
            for i in 0..8 {
                let (a, b) = (plain.stress(i, j), thermo.stress(i, j));
                for row in 0..2 {
                    for col in 0..2 {
                        assert_eq!(a[row][col].to_bits(), b[row][col].to_bits());
                    }
                }
            }
        }
        for _ in 0..5 {
            plain.step(0.001);
            thermo.step(0.001);
        }
        assert_eq!(plain.displacement(), thermo.displacement());
        assert_eq!(plain.velocity(), thermo.velocity());
    }

    /// Binary-friendly positive definite matrix (minors 4, 11, 19):
    /// C11=4, C22=3, C12=1, C66=2, C16=1, C26=0.
    const ANISO_C: [[f64; 3]; 3] = [[4.0, 1.0, 1.0], [1.0, 3.0, 0.0], [1.0, 0.0, 2.0]];

    #[test]
    fn anisotropic_uniaxial_strain_gives_exact_voigt_row() {
        // u = (e x, 0) with e = 0.5 on a 0.25 grid: central differences
        // of the linear field are exact at interior nodes, so
        // eps = (e, 0, 0) and sigma = (C11 e, C12 e, C16 e).
        let mut sim = Elasticity2d::new(8, 8, 0.25, 0.25, 1.0, 9.0, 9.0)
            .with_stiffness_matrix(&ANISO_C)
            .unwrap();
        assert_eq!(sim.stiffness_matrix(), Some(ANISO_C));
        sim.set_displacement(|x, _| [0.5 * x, 0.0]);
        assert_eq!(sim.strain(2, 2), [[0.5, 0.0], [0.0, 0.0]]);
        assert_eq!(sim.stress(2, 2), [[2.0, 0.5], [0.5, 0.5]]);
    }

    #[test]
    fn anisotropic_shear_strain_uses_engineering_gamma() {
        // u = (0, s x) with s = 0.5: eps_xy = s/2, gamma_xy = 2 eps_xy = s,
        // so sigma = (C16 gamma, C26 gamma, C66 gamma) in (sxx, syy, sxy).
        let mut sim = Elasticity2d::new(8, 8, 0.25, 0.25, 1.0, 0.0, 0.0);
        sim.set_stiffness_matrix(&ANISO_C).unwrap();
        sim.set_displacement(|x, _| [0.0, 0.5 * x]);
        let eps = sim.strain(2, 2);
        assert_eq!(eps, [[0.0, 0.25], [0.25, 0.0]]);
        let sigma = sim.stress(2, 2);
        assert_eq!(sigma[0][0], 1.0 * 0.5);
        assert_eq!(sigma[1][1], 0.0);
        assert_eq!(sigma[0][1], 2.0 * 0.5);
        assert_eq!(sigma[1][0], sigma[0][1]);
    }

    #[test]
    fn anisotropic_stress_matches_direct_voigt_product() {
        let c = [[22.0, 9.0, 1.0], [9.0, 18.0, -0.5], [1.0, -0.5, 6.0]];
        let mut sim = Elasticity2d::new(8, 6, 0.125, 0.2, 2.0, 123.0, 456.0);
        sim.set_stiffness_matrix(&c).unwrap();
        sim.set_displacement(|x, y| {
            [
                0.07 * (TAU * x).sin() * (TAU * y).cos(),
                0.05 * (TAU * y).sin() - 0.02 * (TAU * (2.0 * x - y)).cos(),
            ]
        });
        for j in 0..6 {
            for i in 0..8 {
                let eps = sim.strain(i, j);
                let gamma = 2.0 * eps[0][1];
                let expected = [
                    c[0][0] * eps[0][0] + c[0][1] * eps[1][1] + c[0][2] * gamma,
                    c[1][0] * eps[0][0] + c[1][1] * eps[1][1] + c[1][2] * gamma,
                    c[2][0] * eps[0][0] + c[2][1] * eps[1][1] + c[2][2] * gamma,
                ];
                let sigma = sim.stress(i, j);
                assert!((sigma[0][0] - expected[0]).abs() < 1e-10, "{}", sigma[0][0]);
                assert!((sigma[1][1] - expected[1]).abs() < 1e-10, "{}", sigma[1][1]);
                assert!((sigma[0][1] - expected[2]).abs() < 1e-10, "{}", sigma[0][1]);
            }
        }
    }

    #[test]
    fn isotropic_stiffness_reconstruction_matches_isotropic_stress_bitwise() {
        let (lambda, mu) = (1.3, 0.7);
        let c = [
            [lambda + 2.0 * mu, lambda, 0.0],
            [lambda, lambda + 2.0 * mu, 0.0],
            [0.0, 0.0, mu],
        ];
        let mut plain = Elasticity2d::new(8, 6, 0.125, 0.2, 2.0, lambda, mu);
        let mut aniso = Elasticity2d::new(8, 6, 0.125, 0.2, 2.0, 999.0, -999.0)
            .with_stiffness_matrix(&c)
            .unwrap();
        for sim in [&mut plain, &mut aniso] {
            sim.set_displacement(|x, y| {
                [
                    0.07 * (TAU * x).sin() * (TAU * y).cos() + 0.03 * (TAU * (x + y)).sin(),
                    0.05 * (TAU * y).sin() - 0.02 * (TAU * (2.0 * x - y)).cos(),
                ]
            });
        }
        let assert_bitwise_stress = |a: &Elasticity2d, b: &Elasticity2d| {
            for j in 0..6 {
                for i in 0..8 {
                    let (sa, sb) = (a.stress(i, j), b.stress(i, j));
                    for row in 0..2 {
                        for col in 0..2 {
                            assert_eq!(sa[row][col].to_bits(), sb[row][col].to_bits());
                        }
                    }
                }
            }
        };
        assert_bitwise_stress(&plain, &aniso);
        for _ in 0..5 {
            plain.step(0.001);
            aniso.step(0.001);
            assert_bitwise_stress(&plain, &aniso);
        }
        assert_eq!(plain.displacement(), aniso.displacement());
        assert_eq!(plain.velocity(), aniso.velocity());
    }

    #[test]
    fn invalid_stiffness_is_rejected_and_previous_law_is_kept() {
        let mut sim = Elasticity2d::new(4, 4, 0.25, 0.25, 1.0, 1.0, 1.0);
        let indefinite = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            sim.set_stiffness_matrix(&indefinite),
            Err(TensorError::InvalidStiffness(_))
        ));
        assert_eq!(sim.stiffness_matrix(), None);
        // Symmetric but indefinite through the second minor (1 - 4 < 0).
        let indefinite2 = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            sim.set_stiffness_matrix(&indefinite2),
            Err(TensorError::InvalidStiffness(_))
        ));
        let asymmetric = [[2.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            sim.set_stiffness_matrix(&asymmetric),
            Err(TensorError::InvalidStiffness(_))
        ));
        let nonfinite = [[f64::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(matches!(
            sim.set_stiffness_matrix(&nonfinite),
            Err(TensorError::InvalidStiffness(_))
        ));
        sim.set_stiffness_matrix(&ANISO_C).unwrap();
        assert_eq!(sim.stiffness_matrix(), Some(ANISO_C));
        assert!(sim.set_stiffness_matrix(&indefinite).is_err());
        assert_eq!(sim.stiffness_matrix(), Some(ANISO_C));
    }

    #[test]
    fn packed_voigt_stiffness_round_trip() {
        // Packed order [C11, C22, C12, C66, C16, C26].
        let packed = [4.0, 3.0, 1.0, 2.0, 1.0, 0.0];
        assert_eq!(voigt_stiffness_matrix(&packed), ANISO_C);
        assert_eq!(packed_voigt_stiffness(&ANISO_C), packed);
    }

    #[test]
    #[should_panic(expected = "one value per node")]
    fn set_temperature_rejects_wrong_node_count() {
        let mut sim = Elasticity2d::new(2, 2, 0.5, 0.5, 1.0, 1.0, 1.0);
        sim.set_temperature(&[300.0; 3]);
    }
}
