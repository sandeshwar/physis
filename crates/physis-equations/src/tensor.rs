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

/// Periodic isotropic linear elasticity in two dimensions.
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

    /// Set the linear thermal expansion coefficient `alpha` (1/K) and the
    /// stress-free reference temperature `t_ref` (same units as the values
    /// passed to [`Elasticity2d::set_temperature`]). The default
    /// `alpha = 0` disables the thermal strain exactly.
    pub fn set_thermal_expansion(&mut self, alpha: f64, t_ref: f64) {
        self.alpha = alpha;
        self.t_ref = t_ref;
    }

    /// Per-node temperatures in x-fastest order (all zero until set).
    pub fn temperature(&self) -> &[f64] {
        &self.temperature
    }

    /// Linear thermal expansion coefficient `alpha` in 1/K (0 by default).
    pub fn thermal_expansion(&self) -> f64 {
        self.alpha
    }

    /// Stress-free reference temperature paired with `alpha`.
    pub fn reference_temperature(&self) -> f64 {
        self.t_ref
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

    /// Stress `sigma = lambda * tr(eps_el) * I + 2 * mu * eps_el` at node
    /// `(i, j)`, where `eps_el = eps - alpha * (T - T_ref) * I` is the
    /// elastic strain (`eps = sym(grad u)` as returned by
    /// [`Elasticity2d::strain`]). Indices wrap modulo the grid size. When
    /// `alpha = 0` the thermal correction is skipped, preserving the
    /// plain-elasticity arithmetic (and rounding) exactly.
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
    /// based on the longitudinal wave speed.
    pub fn stable_dt(&self) -> f64 {
        0.5 * self.dx.min(self.dy) / ((self.lambda + 2.0 * self.mu) / self.rho).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::Elasticity2d;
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

    #[test]
    #[should_panic(expected = "one value per node")]
    fn set_temperature_rejects_wrong_node_count() {
        let mut sim = Elasticity2d::new(2, 2, 0.5, 0.5, 1.0, 1.0, 1.0);
        sim.set_temperature(&[300.0; 3]);
    }
}
