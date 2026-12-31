//! Two-dimensional D2Q9 lattice Boltzmann method (BGK) in lattice units.
//!
//! Lattice units are used throughout: the lattice spacing and the time
//! step are both one (`dx = dt = 1`), so velocities are in units of
//! `dx/dt`, density is dimensionless, and the kinematic viscosity is
//! `nu = (tau - 1/2) / 3` with speed of sound squared `cs2 = 1/3`.
//!
//! The discrete velocity set and its weights are the standard D2Q9 ones,
//! in the order
//! `c = [(0,0), (1,0), (0,1), (-1,0), (0,-1), (1,1), (-1,1), (-1,-1), (1,-1)]`
//! and `w = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]`, which sum to
//! one and give `sum_i w_i c_i c_i = cs2 * I` with `cs2 = 1/3`.
//! Node `(i, j)` (column `i`, row `j`) is stored at index `j * nx + i` in
//! every per-node vector returned by this module.
//!
//! Boundaries: streaming is periodic in `x`. [`Lbm2d::new`] additionally
//! puts solid rows at the bottom (`j = 0`) and the top (`j = ny - 1`),
//! handled by halfway bounce-back: a population that would stream into a
//! solid node (or out of the vertical range) is returned to its source
//! node with the opposite direction index. The effective no-slip wall is
//! therefore halfway between the last fluid row and the solid row, at
//! `j = 0.5` and `j = ny - 1.5`, so a channel built with `new` has wall
//! separation `H = ny - 2`. [`Lbm2d::new_periodic`] has no solid rows and
//! is periodic in both directions. Solid nodes carry zero populations, so
//! [`Lbm2d::density`] reports `0` and [`Lbm2d::velocity`] reports `(0, 0)`
//! there, and [`Lbm2d::total_mass`] is the fluid mass.
//!
//! Body force is applied in [`Lbm2d::step`] with the forcing term of Guo,
//! Zheng and Shi (Phys. Rev. E 65, 046308, 2002): collision relaxes toward
//! the equilibrium at the mid-step velocity `u + force / (2 rho)`, and each
//! population gains
//! `(1 - 1/(2 tau)) w_i ((c_i - v)/cs2 + (c_i.v) c_i/cs2^2) . force` at that
//! velocity `v`. This adds exactly `force` to the momentum of every fluid
//! node per step at any `tau`. The macroscopic velocity reported by
//! [`Lbm2d::velocity`] is always the raw momentum `sum_i f_i c_i / rho`,
//! without the mid-step shift.

/// Squared lattice speed of sound, `cs2 = 1/3` in lattice units.
pub const CS2: f64 = 1.0 / 3.0;

/// D2Q9 discrete velocities, in lattice units.
const VELOCITY_SET: [[i32; 2]; 9] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
];

/// D2Q9 weights: rest `4/9`, axial `1/9`, diagonal `1/36`. They sum to one.
const WEIGHTS: [f64; 9] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Index of the discrete velocity opposite to each direction.
const OPPOSITE: [usize; 9] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/// Vertical boundary treatment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Boundary {
    /// Periodic in both `x` and `y`; no solid nodes.
    Periodic,
    /// Solid rows at `j = 0` and `j = ny - 1` with bounce-back.
    SolidRows,
}

/// D2Q9 BGK lattice Boltzmann solver on a rectangular lattice.
///
/// Populations live in `f`, indexed by `j * nx + i` and then by the
/// discrete-velocity index. See the module documentation for the lattice
/// units, boundary treatment, and forcing convention.
#[derive(Debug, Clone)]
pub struct Lbm2d {
    nx: usize,
    ny: usize,
    tau: f64,
    f: Vec<[f64; 9]>,
    boundary: Boundary,
}

impl Lbm2d {
    /// Create a channel with solid rows at the bottom and top.
    ///
    /// Streaming is periodic in `x`; populations streaming into a solid
    /// row bounce back to their source node (halfway bounce-back, wall
    /// halfway between the fluid and solid rows). All fluid nodes start
    /// at equilibrium with density `1` and zero velocity.
    ///
    /// # Panics
    ///
    /// Panics if `nx == 0`, `ny < 3` (at least one fluid row is required
    /// between the two solid rows), or `tau <= 0.5` (which would give a
    /// non-positive viscosity).
    pub fn new(nx: usize, ny: usize, tau: f64) -> Self {
        Self::with_boundary(nx, ny, tau, Boundary::SolidRows)
    }

    /// Create a fully periodic lattice with no solid rows.
    ///
    /// All nodes start at equilibrium with density `1` and zero velocity.
    ///
    /// # Panics
    ///
    /// Panics if `nx == 0`, `ny == 0`, or `tau <= 0.5`.
    pub fn new_periodic(nx: usize, ny: usize, tau: f64) -> Self {
        Self::with_boundary(nx, ny, tau, Boundary::Periodic)
    }

    fn with_boundary(nx: usize, ny: usize, tau: f64, boundary: Boundary) -> Self {
        assert!(nx > 0, "nx must be positive");
        assert!(ny > 0, "ny must be positive");
        assert!(tau > 0.5, "tau must exceed 0.5 for positive viscosity");
        if boundary == Boundary::SolidRows {
            assert!(ny >= 3, "solid-row channels need at least one fluid row");
        }
        let mut sim = Self {
            nx,
            ny,
            tau,
            f: vec![[0.0; 9]; nx * ny],
            boundary,
        };
        sim.set_uniform(1.0, [0.0, 0.0]);
        sim
    }

    /// Number of lattice columns (`x` direction).
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of lattice rows (`y` direction), including any solid rows.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// BGK relaxation time in lattice units.
    pub fn tau(&self) -> f64 {
        self.tau
    }

    /// Kinematic viscosity `nu = (tau - 1/2) / 3` in lattice units.
    pub fn viscosity(&self) -> f64 {
        (self.tau - 0.5) / 3.0
    }

    /// Whether node `(i, j)` is solid.
    ///
    /// Solid nodes exist only in the channel created by [`Lbm2d::new`],
    /// where the rows `j = 0` and `j = ny - 1` are solid for every `i`.
    /// Periodic lattices have no solid nodes. Expects `i < nx` and
    /// `j < ny`.
    pub fn is_solid(&self, i: usize, j: usize) -> bool {
        debug_assert!(i < self.nx && j < self.ny);
        self.boundary == Boundary::SolidRows && (j == 0 || j + 1 == self.ny)
    }

    /// D2Q9 equilibrium populations for density `rho` and velocity `u`:
    ///
    /// `f_i = w_i * rho * (1 + c_i.u/cs2 + (c_i.u)^2/(2 cs2^2) - u.u/(2 cs2))`
    ///
    /// with `cs2 = 1/3`. Its zeroth moment is `rho` and its first moment
    /// is `rho * u`.
    pub fn equilibrium(rho: f64, u: [f64; 2]) -> [f64; 9] {
        let u2 = u[0] * u[0] + u[1] * u[1];
        let mut f_eq = [0.0; 9];
        for (k, pop) in f_eq.iter_mut().enumerate() {
            let cu = VELOCITY_SET[k][0] as f64 * u[0] + VELOCITY_SET[k][1] as f64 * u[1];
            *pop = WEIGHTS[k]
                * rho
                * (1.0 + cu / CS2 + cu * cu / (2.0 * CS2 * CS2) - u2 / (2.0 * CS2));
        }
        f_eq
    }

    /// Reset every fluid node to equilibrium at the given uniform state.
    ///
    /// Solid nodes (if any) are set to zero populations.
    pub fn set_uniform(&mut self, rho: f64, u: [f64; 2]) {
        let f_eq = Self::equilibrium(rho, u);
        for j in 0..self.ny {
            for i in 0..self.nx {
                let idx = j * self.nx + i;
                self.f[idx] = if self.is_solid(i, j) { [0.0; 9] } else { f_eq };
            }
        }
    }

    /// Per-node density, indexed by `j * nx + i` (`0` at solid nodes).
    pub fn density(&self) -> Vec<f64> {
        self.f.iter().map(|pops| pops.iter().sum()).collect()
    }

    /// Per-node velocity `sum_i f_i c_i / rho`, indexed by `j * nx + i`.
    ///
    /// This is the raw momentum velocity, without any force shift (see the
    /// module documentation). Solid nodes, whose populations are zero,
    /// report `(0, 0)`.
    pub fn velocity(&self) -> Vec<[f64; 2]> {
        let mut vel = Vec::with_capacity(self.f.len());
        for pops in &self.f {
            let rho: f64 = pops.iter().sum();
            if rho == 0.0 {
                vel.push([0.0, 0.0]);
                continue;
            }
            let mut mom = [0.0; 2];
            for (k, pop) in pops.iter().enumerate() {
                mom[0] += pop * VELOCITY_SET[k][0] as f64;
                mom[1] += pop * VELOCITY_SET[k][1] as f64;
            }
            vel.push([mom[0] / rho, mom[1] / rho]);
        }
        vel
    }

    /// Total fluid mass, the Kahan-compensated sum of all populations.
    pub fn total_mass(&self) -> f64 {
        let mut sum = 0.0;
        let mut comp = 0.0;
        for pops in &self.f {
            for pop in pops {
                let y = *pop - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
        }
        sum
    }

    /// Advance one lattice time step (`dt = 1`) under a uniform body
    /// force density `force` (a force per unit volume, in lattice units).
    ///
    /// Collision is BGK relaxation with the Guo forcing term (see the
    /// module documentation). Streaming
    /// is periodic in `x` and, for periodic lattices, in `y`; in channels
    /// with solid rows, populations that would enter a solid node bounce
    /// back to their source node with the opposite direction index.
    /// Mass is conserved by construction up to floating-point rounding.
    pub fn step(&mut self, force: [f64; 2]) {
        // Collision (in place): f <- f + (f_eq(rho, v) - f) / tau + S(v, F).
        let forcing = 1.0 - 0.5 / self.tau;
        for pops in self.f.iter_mut() {
            let rho: f64 = pops.iter().sum();
            if rho == 0.0 {
                continue;
            }
            let mut mom = [0.0; 2];
            for (k, pop) in pops.iter().enumerate() {
                mom[0] += pop * VELOCITY_SET[k][0] as f64;
                mom[1] += pop * VELOCITY_SET[k][1] as f64;
            }
            let v = [
                (mom[0] + 0.5 * force[0]) / rho,
                (mom[1] + 0.5 * force[1]) / rho,
            ];
            let f_eq = Self::equilibrium(rho, v);
            for k in 0..9 {
                let c = VELOCITY_SET[k].map(f64::from);
                let along = (c[0] * v[0] + c[1] * v[1]) / (CS2 * CS2);
                let push: f64 = (0..2)
                    .map(|axis| ((c[axis] - v[axis]) / CS2 + along * c[axis]) * force[axis])
                    .sum();
                pops[k] += (f_eq[k] - pops[k]) / self.tau + forcing * WEIGHTS[k] * push;
            }
        }

        // Streaming with periodic x and bounce-back at solid rows.
        let mut next = vec![[0.0; 9]; self.f.len()];
        for j in 0..self.ny {
            for i in 0..self.nx {
                if self.is_solid(i, j) {
                    continue;
                }
                let src = j * self.nx + i;
                for (k, pop) in self.f[src].iter().enumerate() {
                    let ni =
                        (i as i64 + VELOCITY_SET[k][0] as i64).rem_euclid(self.nx as i64) as usize;
                    let nj_raw = j as i64 + VELOCITY_SET[k][1] as i64;
                    let (dest, dir) = match self.boundary {
                        Boundary::Periodic => {
                            let nj = nj_raw.rem_euclid(self.ny as i64) as usize;
                            (nj * self.nx + ni, k)
                        }
                        Boundary::SolidRows => {
                            if nj_raw < 0
                                || nj_raw >= self.ny as i64
                                || self.is_solid(ni, nj_raw as usize)
                            {
                                (src, OPPOSITE[k])
                            } else {
                                (nj_raw as usize * self.nx + ni, k)
                            }
                        }
                    };
                    next[dest][dir] += *pop;
                }
            }
        }
        self.f = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibrium_moments_match_rho_and_momentum() {
        let rho = 1.3;
        let u = [0.12, -0.05];
        let f_eq = Lbm2d::equilibrium(rho, u);
        let mass: f64 = f_eq.iter().sum();
        assert!((mass - rho).abs() < 1e-13, "mass {mass} vs rho {rho}");
        for axis in 0..2 {
            let mom: f64 = f_eq
                .iter()
                .enumerate()
                .map(|(k, pop)| pop * VELOCITY_SET[k][axis] as f64)
                .sum();
            let expected = rho * u[axis];
            assert!(
                (mom - expected).abs() < 1e-13,
                "momentum axis {axis}: {mom} vs {expected}"
            );
        }
    }

    #[test]
    fn uniform_flow_is_preserved_periodically() {
        let mut sim = Lbm2d::new_periodic(8, 6, 0.9);
        sim.set_uniform(1.0, [0.1, 0.0]);
        let rho0 = sim.density();
        let u0 = sim.velocity();
        for _ in 0..50 {
            sim.step([0.0, 0.0]);
        }
        let rho1 = sim.density();
        let u1 = sim.velocity();
        for idx in 0..rho0.len() {
            assert!(
                (rho1[idx] - rho0[idx]).abs() < 1e-12,
                "density drift at {idx}"
            );
            for axis in 0..2 {
                assert!(
                    (u1[idx][axis] - u0[idx][axis]).abs() < 1e-12,
                    "velocity drift at {idx} axis {axis}"
                );
            }
        }
    }

    #[test]
    fn mass_is_conserved_with_walls_and_force() {
        let mut sim = Lbm2d::new(16, 12, 1.0);
        assert!(sim.is_solid(0, 0));
        assert!(sim.is_solid(5, 11));
        assert!(!sim.is_solid(5, 6));
        assert!((sim.viscosity() - 1.0 / 6.0).abs() < 1e-15);
        let mass0 = sim.total_mass();
        for _ in 0..500 {
            sim.step([0.001, 0.0]);
        }
        let drift = (sim.total_mass() - mass0).abs();
        assert!(drift < 1e-10, "mass drift {drift} over 500 forced steps");
    }

    #[test]
    fn a_body_force_adds_its_momentum_at_any_relaxation_time() {
        for tau in [0.6, 1.0, 2.0] {
            let force = [1.0e-5, -2.0e-5];
            let mut sim = Lbm2d::new_periodic(4, 4, tau);
            for _ in 0..10 {
                sim.step(force);
            }
            for u in sim.velocity() {
                for axis in 0..2 {
                    let expected = 10.0 * force[axis];
                    assert!((u[axis] / expected - 1.0).abs() < 1e-9, "tau {tau}: {u:?}");
                }
            }
            let (nx, ny) = (2, 19);
            let mut channel = Lbm2d::new(nx, ny, tau);
            let height = (ny - 2) as f64;
            // Ten times the time that momentum takes to cross the channel.
            for _ in 0..(height * height / channel.viscosity()) as usize {
                channel.step([1.0e-5, 0.0]);
            }
            let centre = channel.velocity()[ny / 2 * nx][0];
            // Halfway bounce-back slips by a known amount, and the raw
            // momentum lags the mid-step velocity by half the force.
            let slip = (16.0 * (tau - 0.5) * (tau - 0.5) - 3.0) / 12.0;
            let profile = (height * height / 4.0 + slip) / (2.0 * channel.viscosity());
            let exact = 1.0e-5 * (profile - 0.5);
            assert!(
                (centre / exact - 1.0).abs() < 1e-3,
                "tau {tau}: {centre} {exact}"
            );
        }
    }

    #[test]
    fn poiseuille_matches_parabola() {
        let nx = 4;
        let ny = 13;
        let tau = 1.0;
        let force_x = 5e-4;
        let mut sim = Lbm2d::new(nx, ny, tau);
        let nu = sim.viscosity();
        for _ in 0..20_000 {
            sim.step([force_x, 0.0]);
        }
        // Row-averaged streamwise velocity for each fluid row j = 1..ny-2.
        let vel = sim.velocity();
        let mut profile = Vec::new();
        for j in 1..ny - 1 {
            let row_sum: f64 = (0..nx).map(|i| vel[j * nx + i][0]).sum();
            profile.push(row_sum / nx as f64);
        }
        let fluid_rows = (ny - 2) as f64;
        let fluid_count = nx as f64 * fluid_rows;
        let rho_mean = sim.total_mass() / fluid_count;
        // Halfway bounce-back puts the walls at j = 0.5 and j = ny - 1.5,
        // a separation of H = ny - 2 (11 here). Body-force parabola max:
        // u_max = F H^2 / (8 rho nu).
        let h = fluid_rows;
        let u_max_analytic = force_x * h * h / (8.0 * rho_mean * nu);
        let centre = profile[profile.len() / 2];
        eprintln!(
            "poiseuille: measured centreline {centre:.6} vs analytic (H={h}) {u_max_analytic:.6}"
        );
        assert!(
            centre > 0.0,
            "expected positive centreline velocity, got {centre}"
        );
        assert!(
            (centre - u_max_analytic).abs() < 0.20 * u_max_analytic,
            "centreline {centre} vs analytic {u_max_analytic} differs by more than 20 percent"
        );
        // Top-bottom symmetry: row j mirrors to row ny - 1 - j.
        for (offset, &u_row) in profile.iter().enumerate() {
            let j = offset + 1;
            let mirror = profile[ny - 2 - j];
            assert!(
                (u_row - mirror).abs() < 0.10 * centre,
                "asymmetry at row {j}: {u_row} vs mirror {mirror}"
            );
        }
    }
}
