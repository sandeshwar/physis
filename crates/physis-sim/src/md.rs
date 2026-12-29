//! Molecular dynamics with Lennard-Jones interactions in a periodic
//! orthorhombic box, in SI units throughout: positions in metres,
//! masses in kilograms, times in seconds, `epsilon` in joules and
//! `sigma` in metres. Callers who prefer reduced units must insert
//! `epsilon`, `sigma`, masses and time steps in one mutually consistent
//! unit set; [MdSystem::temperature_reduced] then reports temperature
//! with k_B = 1 in those units, whereas [MdSystem::temperature] always
//! uses the SI [BOLTZMANN] constant and returns kelvin.
//!
//! The pair potential is the 12-6 Lennard-Jones potential
//! `U(r) = 4 eps [(sigma/r)^12 - (sigma/r)^6]`, truncated at the cutoff
//! (2.5 sigma by default) and shifted so that `U(cutoff) = 0`. The force
//! is the unshifted Lennard-Jones force, also truncated at the cutoff,
//! so it jumps discontinuously from its small value at the cutoff to
//! zero. The shifted potential is continuous, so energy remains well
//! defined, but pairs crossing the cutoff cost some integrator accuracy
//! on that step.
//!
//! Pair separations use the minimum-image convention, which is
//! meaningful when the cutoff does not exceed half the shortest box
//! length. Stored positions are *unwrapped*: they may leave the primary
//! cell, forces depend only on minimum-image separations, and the
//! mean-squared displacement follows the unwrapped motion required for
//! diffusion estimates. Summation is direct O(n^2); there are no
//! neighbour lists, Ewald sums or constraints. Integration is velocity
//! Verlet. Temperatures count 3N - 3 degrees of freedom, removing the
//! centre-of-mass motion analytically (use
//! [MdSystem::remove_center_of_mass_velocity] to remove it in fact).

/// Boltzmann constant in J/K (the exact SI value).
pub const BOLTZMANN: f64 = 1.380_649e-23;

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add_scaled(target: &mut V, source: V, scale: f64) {
    target[0] += scale * source[0];
    target[1] += scale * source[1];
    target[2] += scale * source[2];
}

/// Errors returned by the molecular-dynamics constructors and steps.
#[derive(Clone, Debug, PartialEq)]
pub enum MdError {
    /// Particle arrays or a reference configuration have different lengths.
    DimensionMismatch(String),
    /// A parameter value is outside its physical domain.
    InvalidParameter(String),
}

impl std::fmt::Display for MdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch(message) | Self::InvalidParameter(message) => {
                write!(f, "{message}")
            }
        }
    }
}

impl std::error::Error for MdError {}

/// Lennard-Jones parameters. `epsilon` is the well depth in joules
/// (zero is allowed and switches interactions off) and `sigma` is the
/// separation at which the unshifted potential vanishes, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LjParams {
    /// Well depth in joules; nonnegative.
    pub epsilon: f64,
    /// Length scale in metres; positive.
    pub sigma: f64,
    /// Interaction range in metres; pairs at or beyond it do not interact.
    pub cutoff: f64,
}

impl LjParams {
    /// Parameters with the conventional cutoff of 2.5 sigma. The
    /// potential is shifted at the cutoff so `U(cutoff) = 0`; see the
    /// module documentation.
    pub fn new(epsilon: f64, sigma: f64) -> Result<Self, MdError> {
        let params = Self {
            epsilon,
            sigma,
            cutoff: 2.5 * sigma,
        };
        params.validate()?;
        Ok(params)
    }

    /// Override the cutoff radius in metres (must be positive and finite).
    pub fn with_cutoff(mut self, cutoff: f64) -> Result<Self, MdError> {
        self.cutoff = cutoff;
        self.validate()?;
        Ok(self)
    }

    /// The unshifted potential at the cutoff, subtracted from every
    /// pair potential inside the cutoff so the shifted potential
    /// vanishes at the cutoff.
    pub fn cutoff_shift(&self) -> f64 {
        lj_potential_unshifted(self.cutoff, self.epsilon, self.sigma)
    }

    fn validate(&self) -> Result<(), MdError> {
        if !self.epsilon.is_finite() || self.epsilon < 0. {
            return Err(MdError::InvalidParameter(format!(
                "epsilon must be finite and nonnegative, got {}",
                self.epsilon
            )));
        }
        if !self.sigma.is_finite() || self.sigma <= 0. {
            return Err(MdError::InvalidParameter(format!(
                "sigma must be finite and positive, got {}",
                self.sigma
            )));
        }
        if !self.cutoff.is_finite() || self.cutoff <= 0. {
            return Err(MdError::InvalidParameter(format!(
                "cutoff must be finite and positive, got {}",
                self.cutoff
            )));
        }
        Ok(())
    }
}

/// Unshifted 12-6 Lennard-Jones potential
/// `4 eps [(sigma/r)^12 - (sigma/r)^6]`. Zero separation with a positive
/// `epsilon` returns positive infinity; `epsilon = 0` always returns zero.
fn lj_potential_unshifted(r: f64, epsilon: f64, sigma: f64) -> f64 {
    if epsilon == 0. {
        return 0.;
    }
    if r <= 0. {
        return f64::INFINITY;
    }
    let ratio = sigma / r;
    let sr2 = ratio * ratio;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    4. * epsilon * (sr12 - sr6)
}

/// Shifted Lennard-Jones pair potential at separation `r`: the unshifted
/// potential minus its value at `cutoff`, and zero at or beyond the
/// cutoff. With `cutoff = f64::INFINITY` the shift vanishes and this is
/// the plain Lennard-Jones potential. A nonpositive cutoff means no
/// interaction range and therefore a zero potential.
pub fn lj_potential(r: f64, epsilon: f64, sigma: f64, cutoff: f64) -> f64 {
    if epsilon == 0. || r >= cutoff {
        return 0.;
    }
    lj_potential_unshifted(r, epsilon, sigma) - lj_potential_unshifted(cutoff, epsilon, sigma)
}

/// Signed radial Lennard-Jones force magnitude
/// `24 eps / r * [2 (sigma/r)^12 - (sigma/r)^6]`, with no cutoff applied.
/// The sign convention matches the force on the first particle of a pair
/// along `r_i - r_j`: positive is repulsive (inside
/// `r_min = 2^(1/6) sigma`), negative is attractive (outside `r_min`,
/// where the force pulls the particle toward its partner) and zero at
/// `r_min`. Pair forces in [MdSystem] are this magnitude divided by `r`,
/// times the minimum-image separation vector, for `r < cutoff` only.
/// Zero separation with a positive `epsilon` returns positive infinity;
/// `epsilon = 0` always returns zero.
pub fn lj_force_magnitude(r: f64, epsilon: f64, sigma: f64) -> f64 {
    if epsilon == 0. {
        return 0.;
    }
    if r <= 0. {
        return f64::INFINITY;
    }
    let ratio = sigma / r;
    let sr2 = ratio * ratio;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    24. * epsilon / r * (2. * sr12 - sr6)
}
/// Minimum-image separation `a - b` in an orthorhombic periodic box
/// with the given cell lengths.
fn minimum_image(a: V, b: V, cell: V) -> V {
    std::array::from_fn(|k| {
        let mut d = a[k] - b[k];
        d -= cell[k] * (d / cell[k]).round();
        d
    })
}

/// A periodic Lennard-Jones particle system integrated by velocity Verlet.
/// Fields are public for direct inspection; the constructor validates the
/// system, and [MdSystem::step] revalidates lengths and masses in case
/// fields were edited afterwards. Calling [MdSystem::compute_forces]
/// refreshes `forces` after manual edits to `positions`, `cell` or
/// `params`. Positions are unwrapped (see the module documentation).
#[derive(Clone, Debug)]
pub struct MdSystem {
    /// Unwrapped particle positions in metres.
    pub positions: Vec<V>,
    /// Particle velocities in m/s.
    pub velocities: Vec<V>,
    /// Forces at `positions`, in newtons. Refreshed by
    /// [MdSystem::compute_forces] and at every [MdSystem::step].
    pub forces: Vec<V>,
    /// Particle masses in kilograms; all positive.
    pub masses: Vec<f64>,
    /// Lennard-Jones parameters.
    pub params: LjParams,
    /// Periodic cell lengths in metres; all positive.
    pub cell: V,
    /// Elapsed simulated time in seconds.
    pub time: f64,
    /// Unwrapped reference positions for the mean-squared displacement.
    reference: Vec<V>,
}

impl MdSystem {
    /// Build a system and compute its initial forces. All three particle
    /// arrays must have the same length, every position and velocity
    /// component must be finite, every mass must be positive and finite,
    /// every cell length must be positive and finite, and `params` must
    /// be valid. The starting positions become the displacement
    /// reference; see [MdSystem::reset_reference].
    pub fn new(
        positions: Vec<V>,
        velocities: Vec<V>,
        masses: Vec<f64>,
        cell: V,
        params: LjParams,
    ) -> Result<Self, MdError> {
        if positions.len() != velocities.len() || positions.len() != masses.len() {
            return Err(MdError::DimensionMismatch(format!(
                "positions ({}), velocities ({}) and masses ({}) must have equal lengths",
                positions.len(),
                velocities.len(),
                masses.len()
            )));
        }
        params.validate()?;
        if cell
            .iter()
            .any(|length| !length.is_finite() || *length <= 0.)
        {
            return Err(MdError::InvalidParameter(format!(
                "cell lengths must be finite and positive, got {cell:?}"
            )));
        }
        if positions.iter().flatten().any(|x| !x.is_finite()) {
            return Err(MdError::InvalidParameter(
                "positions must be finite".to_string(),
            ));
        }
        if velocities.iter().flatten().any(|v| !v.is_finite()) {
            return Err(MdError::InvalidParameter(
                "velocities must be finite".to_string(),
            ));
        }
        if masses.iter().any(|m| !m.is_finite() || *m <= 0.) {
            return Err(MdError::InvalidParameter(
                "masses must be finite and positive".to_string(),
            ));
        }
        let reference = positions.clone();
        let mut system = Self {
            positions,
            velocities,
            forces: Vec::new(),
            masses,
            params,
            cell,
            time: 0.,
            reference,
        };
        system.compute_forces();
        Ok(system)
    }

    /// Number of particles.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the system has no particles.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Check that the particle arrays still agree and stay physical.
    /// Guards steps against direct edits of the public fields.
    fn check_consistent(&self) -> Result<(), MdError> {
        if self.positions.len() != self.velocities.len()
            || self.positions.len() != self.masses.len()
        {
            return Err(MdError::DimensionMismatch(format!(
                "positions ({}), velocities ({}) and masses ({}) must have equal lengths",
                self.positions.len(),
                self.velocities.len(),
                self.masses.len()
            )));
        }
        self.params.validate()?;
        if self
            .cell
            .iter()
            .any(|length| !length.is_finite() || *length <= 0.)
        {
            return Err(MdError::InvalidParameter(format!(
                "cell lengths must be finite and positive, got {:?}",
                self.cell
            )));
        }
        if self.masses.iter().any(|m| !m.is_finite() || *m <= 0.) {
            return Err(MdError::InvalidParameter(
                "masses must be finite and positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Recompute all pair forces at the current positions by direct
    /// O(n^2) summation with the minimum-image convention. Pairs at or
    /// beyond the cutoff contribute nothing, and a pair at exactly zero
    /// separation (which has no defined force direction) is skipped
    /// rather than poisoning the state with NaNs; its potential energy
    /// is still infinite. With `epsilon = 0` all forces are zero.
    pub fn compute_forces(&mut self) {
        self.forces.clear();
        self.forces.resize(self.positions.len(), [0.; 3]);
        if self.params.epsilon == 0. {
            return;
        }
        let cutoff2 = self.params.cutoff * self.params.cutoff;
        let count = self.positions.len();
        for i in 0..count {
            for j in (i + 1)..count {
                let rij = minimum_image(self.positions[i], self.positions[j], self.cell);
                let r2 = dot(rij, rij);
                if r2 == 0. || r2 >= cutoff2 {
                    continue;
                }
                let r = r2.sqrt();
                let coefficient = lj_force_magnitude(r, self.params.epsilon, self.params.sigma) / r;
                let force = [
                    coefficient * rij[0],
                    coefficient * rij[1],
                    coefficient * rij[2],
                ];
                add_scaled(&mut self.forces[i], force, 1.);
                add_scaled(&mut self.forces[j], force, -1.);
            }
        }
    }

    /// Total kinetic energy, sum of m v^2 / 2 over the particles.
    pub fn kinetic_energy(&self) -> f64 {
        self.masses
            .iter()
            .zip(&self.velocities)
            .map(|(mass, velocity)| 0.5 * mass * dot(*velocity, *velocity))
            .sum()
    }

    /// Total shifted Lennard-Jones potential energy, recomputed from
    /// the current positions (minimum image, zero beyond the cutoff).
    /// Coincident particles give positive infinity.
    pub fn potential_energy(&self) -> f64 {
        if self.params.epsilon == 0. {
            return 0.;
        }
        let cutoff2 = self.params.cutoff * self.params.cutoff;
        let shift = self.params.cutoff_shift();
        let mut total = 0.;
        let count = self.positions.len();
        for i in 0..count {
            for j in (i + 1)..count {
                let rij = minimum_image(self.positions[i], self.positions[j], self.cell);
                let r2 = dot(rij, rij);
                if r2 >= cutoff2 {
                    continue;
                }
                total += lj_potential_unshifted(r2.sqrt(), self.params.epsilon, self.params.sigma)
                    - shift;
            }
        }
        total
    }

    /// Kinetic plus potential energy.
    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy()
    }

    fn degrees_of_freedom(&self) -> f64 {
        let count = self.len();
        if count < 2 {
            0.
        } else {
            (3 * count - 3) as f64
        }
    }

    /// Temperature in kelvin from `KE = (3N - 3) k_B T / 2`, counting
    /// 3N - 3 degrees of freedom so the centre-of-mass motion does not
    /// contribute. Zero for fewer than two particles (the measured
    /// kinetic energy then has no thermal degrees of freedom).
    pub fn temperature(&self) -> f64 {
        let dof = self.degrees_of_freedom();
        if dof == 0. {
            0.
        } else {
            2. * self.kinetic_energy() / (dof * BOLTZMANN)
        }
    }

    /// Temperature with k_B = 1 in the unit set of the inserted
    /// parameters: `T = 2 KE / (3N - 3)`. Useful for reduced-unit work;
    /// with SI inputs it differs from [MdSystem::temperature] by the
    /// Boltzmann constant.
    pub fn temperature_reduced(&self) -> f64 {
        let dof = self.degrees_of_freedom();
        if dof == 0. {
            0.
        } else {
            2. * self.kinetic_energy() / dof
        }
    }

    /// Total momentum, sum of m v over the particles.
    pub fn total_momentum(&self) -> [f64; 3] {
        let mut total = [0.; 3];
        for (mass, velocity) in self.masses.iter().zip(&self.velocities) {
            add_scaled(&mut total, *velocity, *mass);
        }
        total
    }

    /// Centre-of-mass velocity (zero for an empty system).
    pub fn center_of_mass_velocity(&self) -> V {
        let total_mass: f64 = self.masses.iter().sum();
        if total_mass == 0. {
            return [0.; 3];
        }
        let momentum = self.total_momentum();
        [
            momentum[0] / total_mass,
            momentum[1] / total_mass,
            momentum[2] / total_mass,
        ]
    }

    /// Centre of mass of the unwrapped positions (zero when empty).
    pub fn center_of_mass(&self) -> V {
        let total_mass: f64 = self.masses.iter().sum();
        if total_mass == 0. {
            return [0.; 3];
        }
        let mut weighted = [0.; 3];
        for (mass, position) in self.masses.iter().zip(&self.positions) {
            add_scaled(&mut weighted, *position, *mass);
        }
        [
            weighted[0] / total_mass,
            weighted[1] / total_mass,
            weighted[2] / total_mass,
        ]
    }

    /// Subtract the centre-of-mass velocity from every particle, so
    /// the total momentum becomes (numerically) zero. Pair forces do
    /// not change the total momentum, so this frame is preserved by
    /// [MdSystem::step].
    pub fn remove_center_of_mass_velocity(&mut self) {
        let com = self.center_of_mass_velocity();
        for velocity in &mut self.velocities {
            let old = *velocity;
            *velocity = [old[0] - com[0], old[1] - com[1], old[2] - com[2]];
        }
    }

    /// Advance by `dt` seconds with velocity Verlet: half-kick by the
    /// stored forces, drift, recompute forces, half-kick. `dt` must be
    /// positive and finite. The stored forces must correspond to the
    /// current positions (the constructor and every step maintain them;
    /// after manual edits to `positions`, `cell` or `params`, call
    /// [MdSystem::compute_forces] first).
    pub fn step(&mut self, dt: f64) -> Result<(), MdError> {
        if !dt.is_finite() || dt <= 0. {
            return Err(MdError::InvalidParameter(format!(
                "time step must be finite and positive, got {dt}"
            )));
        }
        self.check_consistent()?;
        if self.forces.len() != self.len() {
            self.compute_forces();
        }
        self.half_kick(dt);
        for (position, velocity) in self.positions.iter_mut().zip(&self.velocities) {
            add_scaled(position, *velocity, dt);
        }
        self.time += dt;
        self.compute_forces();
        self.half_kick(dt);
        Ok(())
    }

    fn half_kick(&mut self, dt: f64) {
        for ((velocity, force), mass) in self
            .velocities
            .iter_mut()
            .zip(&self.forces)
            .zip(&self.masses)
        {
            add_scaled(velocity, *force, 0.5 * dt / mass);
        }
    }

    /// Reference positions for [MdSystem::msd]: the positions at
    /// construction, or at the last [MdSystem::reset_reference].
    pub fn reference_positions(&self) -> &[V] {
        &self.reference
    }

    /// Make the current positions the displacement reference, so
    /// [MdSystem::msd] restarts from zero.
    pub fn reset_reference(&mut self) {
        self.reference.clone_from(&self.positions);
    }

    /// Mean-squared displacement from `reference` per particle, using
    /// unwrapped positions (no periodic folding), which is what
    /// diffusion analysis needs. `reference` must have one entry per
    /// particle; an empty system has zero displacement.
    pub fn msd_from(&self, reference: &[V]) -> Result<f64, MdError> {
        if reference.len() != self.len() {
            return Err(MdError::DimensionMismatch(format!(
                "reference ({}) must have one entry per particle ({})",
                reference.len(),
                self.len()
            )));
        }
        if self.is_empty() {
            return Ok(0.);
        }
        let total: f64 = self
            .positions
            .iter()
            .zip(reference)
            .map(|(position, reference)| {
                let displacement = [
                    position[0] - reference[0],
                    position[1] - reference[1],
                    position[2] - reference[2],
                ];
                dot(displacement, displacement)
            })
            .sum();
        Ok(total / self.len() as f64)
    }

    /// Mean-squared displacement from [MdSystem::reference_positions].
    /// Zero if the public fields were edited into disagreement.
    pub fn msd(&self) -> f64 {
        self.msd_from(&self.reference).unwrap_or(0.)
    }

    /// One Berendsen thermostat coupling: scale every velocity by
    /// `sqrt(1 + (dt/tau) (T_target / T - 1))`, which relaxes the
    /// measured [MdSystem::temperature] toward `target_temp` in kelvin
    /// with time constant `tau`. This is a
    /// deterministic feedback scaling, not a canonical sampler. The
    /// centre-of-mass velocity is scaled along with the rest; remove
    /// it first where that matters.
    ///
    /// If the current temperature is exactly zero the velocities are
    /// all zero (or there are no thermal degrees of freedom), scaling
    /// cannot heat the system and the call is a documented no-op. If
    /// `dt >= tau` and the target is below the current temperature the
    /// unclamped factor would go negative under the root; the scale
    /// factor is then clamped at zero, stopping every particle.
    pub fn berendsen_thermostat(
        &mut self,
        dt: f64,
        tau: f64,
        target_temp: f64,
    ) -> Result<(), MdError> {
        if !dt.is_finite() || dt <= 0. {
            return Err(MdError::InvalidParameter(format!(
                "time step must be finite and positive, got {dt}"
            )));
        }
        if !tau.is_finite() || tau <= 0. {
            return Err(MdError::InvalidParameter(format!(
                "thermostat time constant must be finite and positive, got {tau}"
            )));
        }
        if !target_temp.is_finite() || target_temp < 0. {
            return Err(MdError::InvalidParameter(format!(
                "target temperature must be finite and nonnegative, got {target_temp}"
            )));
        }
        self.check_consistent()?;
        let current = self.temperature();
        if current == 0. {
            return Ok(());
        }
        let factor = 1. + (dt / tau) * (target_temp / current - 1.);
        let lambda = factor.max(0.).sqrt();
        for velocity in &mut self.velocities {
            velocity[0] *= lambda;
            velocity[1] *= lambda;
            velocity[2] *= lambda;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
        (actual - expected).abs() <= tolerance
    }

    /// Deterministic pseudo-random value in [-1, 1] for test fixtures.
    fn jitter(seed: usize) -> f64 {
        let x = (seed.wrapping_mul(2_654_435_761) >> 9) % 2001;
        x as f64 / 1000. - 1.
    }

    #[test]
    fn lj_potential_analytic_values() {
        let (eps, sigma) = (1.5, 0.7);
        let r_min = sigma * 2f64.powf(1. / 6.);
        // Unshifted (infinite cutoff): -eps at the minimum, 0 at sigma.
        assert!(close(
            lj_potential(r_min, eps, sigma, f64::INFINITY),
            -eps,
            1e-12 * eps
        ));
        assert!(close(
            lj_potential(sigma, eps, sigma, f64::INFINITY),
            0.,
            1e-12 * eps
        ));
        // Finite cutoff shifts by U(cutoff).
        let rc = 2.5 * sigma;
        let sr6 = (sigma / rc).powf(6.);
        let shift = 4. * eps * (sr6 * sr6 - sr6);
        assert!(close(
            lj_potential(r_min, eps, sigma, rc),
            -eps - shift,
            1e-12 * eps
        ));
        assert!(close(
            lj_potential(sigma, eps, sigma, rc),
            -shift,
            1e-12 * eps
        ));
        assert_eq!(lj_potential(rc, eps, sigma, rc), 0.);
        assert_eq!(lj_potential(3. * sigma, eps, sigma, rc), 0.);
        assert_eq!(lj_potential(0.5 * sigma, 0., sigma, rc), 0.);
    }

    #[test]
    fn lj_force_analytic_values() {
        let (eps, sigma) = (1.5, 0.7);
        let r_min = sigma * 2f64.powf(1. / 6.);
        let scale = 24. * eps / r_min;
        assert!(lj_force_magnitude(r_min, eps, sigma).abs() < 1e-10 * scale);
        // At r = sigma: 24 eps/sigma * (2 - 1), repulsive.
        assert!(close(
            lj_force_magnitude(sigma, eps, sigma),
            24. * eps / sigma,
            1e-12 * eps / sigma
        ));
        // At r = 2 sigma: sign is attractive (negative).
        let expected = 24. * eps / (2. * sigma) * (2. / 4096. - 1. / 64.);
        assert!(close(
            lj_force_magnitude(2. * sigma, eps, sigma),
            expected,
            1e-12 * eps / sigma
        ));
        assert!(expected < 0.);
        assert_eq!(lj_force_magnitude(sigma, 0., sigma), 0.);
    }

    fn two_atom(separation: f64) -> MdSystem {
        MdSystem::new(
            vec![[0., 0., 0.], [separation, 0., 0.]],
            vec![[0.; 3]; 2],
            vec![1., 1.],
            [10.; 3],
            LjParams::new(1., 1.).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn pair_force_direction_and_potential() {
        // Outside r_min the force on atom 0 points toward its partner.
        let attractive = two_atom(1.5);
        assert!(attractive.forces[0][0] > 0.);
        assert!(attractive.forces[1][0] < 0.);
        assert!(close(
            attractive.potential_energy(),
            lj_potential(1.5, 1., 1., 2.5),
            1e-14
        ));
        // Inside r_min it is repulsive.
        let repulsive = two_atom(0.9);
        assert!(repulsive.forces[0][0] < 0.);
        assert!(repulsive.forces[1][0] > 0.);
        for system in [&attractive, &repulsive] {
            assert!(close(system.forces[0][0] + system.forces[1][0], 0., 1e-12));
            assert_eq!(system.forces[0][1], 0.);
            assert_eq!(system.forces[0][2], 0.);
        }
        // At r_min the pair force vanishes.
        let r_min = 2f64.powf(1. / 6.);
        let at_minimum = two_atom(r_min);
        assert!(at_minimum.forces[0][0].abs() < 1e-10);
    }

    #[test]
    fn minimum_image_across_boundary() {
        // Atoms near opposite faces are 0.2 apart through the boundary,
        // deep in the repulsive core, so atom 0 is pushed in +x.
        let system = MdSystem::new(
            vec![[0.1, 5., 5.], [9.9, 5., 5.]],
            vec![[0.; 3]; 2],
            vec![1., 1.],
            [10.; 3],
            LjParams::new(1., 1.).unwrap(),
        )
        .unwrap();
        assert!(system.forces[0][0] > 0.);
        assert!(close(system.forces[1][0], -system.forces[0][0], 1e-9));
    }

    #[test]
    fn constructor_and_step_validation() {
        assert!(matches!(
            LjParams::new(-1., 1.),
            Err(MdError::InvalidParameter(_))
        ));
        assert!(matches!(
            LjParams::new(1., 0.),
            Err(MdError::InvalidParameter(_))
        ));
        assert!(matches!(
            LjParams::new(f64::INFINITY, 1.),
            Err(MdError::InvalidParameter(_))
        ));
        assert!(matches!(
            LjParams::new(1., 1.).unwrap().with_cutoff(0.),
            Err(MdError::InvalidParameter(_))
        ));
        let params = LjParams::new(1., 1.).unwrap();
        assert!(matches!(
            MdSystem::new(vec![[0.; 3]], vec![[0.; 3]; 2], vec![1.], [10.; 3], params),
            Err(MdError::DimensionMismatch(_))
        ));
        assert!(matches!(
            MdSystem::new(
                vec![[0.; 3]],
                vec![[0.; 3]],
                vec![1.],
                [10., 0., 10.],
                params
            ),
            Err(MdError::InvalidParameter(_))
        ));
        assert!(matches!(
            MdSystem::new(vec![[0.; 3]], vec![[0.; 3]], vec![0.], [10.; 3], params),
            Err(MdError::InvalidParameter(_))
        ));
        let mut system = two_atom(1.5);
        assert!(matches!(system.step(0.), Err(MdError::InvalidParameter(_))));
        assert!(matches!(
            system.berendsen_thermostat(0.1, 0., 300.),
            Err(MdError::InvalidParameter(_))
        ));
        assert!(matches!(
            system.berendsen_thermostat(0.1, 1., -1.),
            Err(MdError::InvalidParameter(_))
        ));
    }

    #[test]
    fn temperature_counts_three_n_minus_three() {
        let mut system = MdSystem::new(
            vec![[0.; 3], [5., 0., 0.]],
            vec![[3., 0., 0.], [-3., 0., 0.]],
            vec![2., 2.],
            [10.; 3],
            LjParams::new(0., 1.).unwrap(),
        )
        .unwrap();
        assert_eq!(system.kinetic_energy(), 18.);
        assert_eq!(system.temperature_reduced(), 12.);
        let expected = 12. / BOLTZMANN;
        assert!(((system.temperature() - expected) / expected).abs() < 1e-12);
        system.velocities = vec![[4., 0., 0.], [0.; 3]];
        system.remove_center_of_mass_velocity();
        assert_eq!(system.velocities, vec![[2., 0., 0.], [-2., 0., 0.]]);
        assert!(system.total_momentum().iter().all(|p| *p == 0.));
    }

    #[test]
    fn berendsen_relaxes_toward_target() {
        let mut system = MdSystem::new(
            vec![[0.; 3], [5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
            vec![
                [0.1, 0., 0.],
                [0., 0.2, 0.],
                [0.05, 0., 0.1],
                [-0.1, 0.05, 0.],
            ],
            vec![1.; 4],
            [10.; 3],
            LjParams::new(0., 1.).unwrap(),
        )
        .unwrap();
        let reduced0 = system.temperature_reduced();
        let target = 10. * system.temperature();
        // One coupling with dt/tau = 0.1 toward 10 T multiplies T by
        // 1 + 0.1 * (10 - 1) = 1.9.
        system.berendsen_thermostat(0.1, 1., target).unwrap();
        let reduced1 = system.temperature_reduced();
        assert!(((reduced1 - 1.9 * reduced0) / reduced0).abs() < 1e-12);
        // Sustained coupling with ideal-gas dynamics converges.
        for _ in 0..300 {
            system.step(0.05).unwrap();
            system.berendsen_thermostat(0.05, 1., target).unwrap();
        }
        let error = (system.temperature() - target).abs() / target;
        assert!(error < 0.01, "temperature still {error:.3} from target");
        // Zero velocities cannot be scaled up: documented no-op.
        let mut cold = MdSystem::new(
            vec![[0.; 3], [5., 0., 0.]],
            vec![[0.; 3]; 2],
            vec![1.; 2],
            [10.; 3],
            LjParams::new(0., 1.).unwrap(),
        )
        .unwrap();
        cold.berendsen_thermostat(0.1, 1., 300.).unwrap();
        assert_eq!(cold.velocities, vec![[0.; 3]; 2]);
        assert_eq!(cold.temperature(), 0.);
    }

    #[test]
    fn msd_is_ballistic_for_ideal_gas() {
        let mut system = MdSystem::new(
            vec![[0.; 3], [5., 5., 5.], [2., 0., 0.]],
            vec![[1., 0., 0.], [0., 2., 0.], [1., 1., 1.]],
            vec![1.; 3],
            [10.; 3],
            LjParams::new(0., 1.).unwrap(),
        )
        .unwrap();
        assert_eq!(system.msd(), 0.);
        for _ in 0..5 {
            system.step(0.1).unwrap();
        }
        // Mean squared speed is (1 + 4 + 3) / 3, ballistic in t^2.
        let mean_v2 = 8. / 3.;
        let at_half = system.msd();
        assert!(((at_half - mean_v2 * 0.25) / (mean_v2 * 0.25)).abs() < 1e-12);
        for _ in 0..5 {
            system.step(0.1).unwrap();
        }
        let at_one = system.msd();
        assert!(((at_one - mean_v2) / mean_v2).abs() < 1e-12);
        assert!(at_one > at_half);
        let reference = system.reference_positions().to_vec();
        assert!(close(system.msd_from(&reference).unwrap(), at_one, 1e-15));
        assert!(matches!(
            system.msd_from(&reference[..2]),
            Err(MdError::DimensionMismatch(_))
        ));
        system.reset_reference();
        assert_eq!(system.msd(), 0.);
        // Unwrapped: leaving the primary cell does not fold the MSD.
        let mut crossing = MdSystem::new(
            vec![[0.; 3]],
            vec![[12., 0., 0.]],
            vec![1.],
            [1.; 3],
            LjParams::new(0., 1.).unwrap(),
        )
        .unwrap();
        crossing.step(0.1).unwrap();
        assert!(close(crossing.msd(), 1.44, 1e-12));
    }

    fn argon_like_system() -> MdSystem {
        // Argon-like SI inputs: eps/kB = 120 K, sigma = 3.4e-10 m,
        // atomic mass 6.63e-26 kg. Deterministic jittered 4x4x2 lattice.
        let mass = 6.63e-26;
        let params = LjParams::new(BOLTZMANN * 120., 3.4e-10).unwrap();
        let spacing_xy = 5.5e-10;
        let spacing_z = 1.3e-9;
        let thermal = (BOLTZMANN * 120. / mass).sqrt();
        let mut positions = Vec::with_capacity(32);
        let mut velocities = Vec::with_capacity(32);
        for index in 0..32 {
            let ix = index % 4;
            let iy = (index / 4) % 4;
            let iz = index / 16;
            positions.push([
                ix as f64 * spacing_xy + jitter(index + 7) * 1e-11,
                iy as f64 * spacing_xy + jitter(index + 31) * 1e-11,
                iz as f64 * spacing_z + jitter(index + 57) * 1e-11,
            ]);
            velocities.push([
                jitter(index * 3 + 101) * 0.6 * thermal,
                jitter(index * 3 + 102) * 0.6 * thermal,
                jitter(index * 3 + 103) * 0.6 * thermal,
            ]);
        }
        let mut system = MdSystem::new(
            positions,
            velocities,
            vec![mass; 32],
            [4. * spacing_xy, 4. * spacing_xy, 2. * spacing_z],
            params,
        )
        .unwrap();
        system.remove_center_of_mass_velocity();
        system
    }

    #[test]
    fn nve_energy_and_momentum_conservation() {
        let mut system = argon_like_system();
        let energy0 = system.total_energy();
        let momentum0 = system.total_momentum();
        let momentum_scale: f64 = system
            .masses
            .iter()
            .zip(&system.velocities)
            .map(|(mass, v)| mass * (v[0].abs() + v[1].abs() + v[2].abs()))
            .sum();
        assert!(system.kinetic_energy() > 0.);
        assert!(system.potential_energy().is_finite());
        let dt = 2e-15;
        for _ in 0..2000 {
            system.step(dt).unwrap();
        }
        let energy1 = system.total_energy();
        let drift = (energy1 - energy0) / energy0.abs();
        let momentum1 = system.total_momentum();
        let momentum_drift = (0..3)
            .map(|k| (momentum1[k] - momentum0[k]).abs())
            .fold(0., f64::max)
            / momentum_scale;
        eprintln!(
            "NVE argon-like LJ: E0={energy0:.8e} J, E1={energy1:.8e} J, relative drift={drift:.3e}, momentum relative drift={momentum_drift:.3e}, time={:.3e} s",
            system.time
        );
        assert!((system.time - 2000. * dt).abs() < 1e-18);
        assert!(drift.abs() < 1e-4, "relative energy drift {drift:.3e}");
        assert!(
            momentum_drift < 1e-12,
            "relative momentum drift {momentum_drift:.3e}"
        );
    }
}
