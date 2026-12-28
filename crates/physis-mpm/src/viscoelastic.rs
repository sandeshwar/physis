//! Viscoelasticity: a standard linear solid on particle stress.
//!
//! Blueprint §6.2 asks MPM for large-deformation soft tissue, and tissue is
//! viscoelastic: under a held strain the stress decays toward a long-time
//! elastic value, and under a held load the strain creeps up to the equilibrium
//! value. The elastic core in [`crate::solver`] is left untouched; this module
//! adds an opt-in **standard linear solid** (Zener) built around the existing
//! [`NeoHookean`] law.
//!
//! ## Constitutive model
//!
//! The instantaneous response is the [`NeoHookean`] stress `τ₀(F)`. A fraction
//! `r ∈ (0, 1]` of the stiffness is the equilibrium spring, and the remaining
//! `1 − r` is a Maxwell branch that relaxes with time constant `τ`:
//!
//! ```text
//! τ(F, q) = r τ₀(F) + q
//! q̇ + q/τ = (1 − r) d/dt τ₀(F)
//! ```
//!
//! so a step to `F` produces `q(0⁺) = (1 − r) τ₀(F)` and then, at fixed `F`,
//! `q(t) = q(0⁺) e^{-t/τ}`. The stress therefore decays exponentially toward
//! the equilibrium value `r τ₀(F)`, while a rapid loading sees the full
//! instantaneous modulus. Inverting the same law under a constant load gives
//! creep toward the equilibrium neo-Hookean strain with the retarded time
//! `τ_c = τ / r`.
//!
//! The state is integrated with the exact exponential integrator for a
//! piecewise-linear target `T(t) = (1 − r) τ₀(F(t))`:
//!
//! ```text
//! q_{n+1} = e^{-dt/τ} q_n + (τ/dt)(1 − e^{-dt/τ})(T_{n+1} − T_n)
//! ```
//!
//! so the fixed-strain relaxation is exponential to machine precision rather
//! than to first order in `dt`. The `τ → ∞` limit is elastic: no relaxation
//! happens and the stress is bit-identical to the undamped [`NeoHookean`]
//! stress, which is what makes the viscoelastic solver reproduce the elastic
//! path when the relaxation is switched off.

use std::fmt;

use physis_discir::Grid3D;

use crate::mat3::{Mat3, dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::solver::MpmConfig;
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit};

/// Errors from building or stepping a viscoelastic body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViscoelasticError {
    /// The relaxation time must be positive (finite, or `INFINITY` for elastic).
    NonPositiveRelaxationTime,
    /// The relaxed stiffness fraction must lie in `(0, 1]`.
    InvalidRelaxedFraction,
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's state is no longer finite.
    NonFiniteState(usize),
}

impl fmt::Display for ViscoelasticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ViscoelasticError::NonPositiveRelaxationTime => {
                f.write_str("relaxation time must be positive")
            }
            ViscoelasticError::InvalidRelaxedFraction => {
                f.write_str("relaxed fraction must lie in (0, 1]")
            }
            ViscoelasticError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            ViscoelasticError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for ViscoelasticError {}

/// A standard linear solid: a neo-Hookean equilibrium spring in parallel with
/// a neo-Hookean Maxwell branch of relaxation time `τ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viscoelastic {
    instantaneous: NeoHookean,
    equilibrium: NeoHookean,
    relaxed_fraction: f64,
    relaxation_time: f64,
}

impl Viscoelastic {
    /// Builds a viscoelastic material from the instantaneous elastic law, the
    /// relaxed stiffness fraction `r` and the relaxation time `τ`.
    ///
    /// `r` is the fraction of the instantaneous stiffness that survives at
    /// long time (`τ → ∞` is the elastic limit and ignores `r`). Pass
    /// [`f64::INFINITY`] for `relaxation_time` to recover pure elasticity.
    pub fn new(
        instantaneous: NeoHookean,
        relaxed_fraction: f64,
        relaxation_time: f64,
    ) -> Result<Self, ViscoelasticError> {
        if !(relaxed_fraction.is_finite() && relaxed_fraction > 0.0 && relaxed_fraction <= 1.0) {
            return Err(ViscoelasticError::InvalidRelaxedFraction);
        }
        if relaxation_time.is_nan() || relaxation_time <= 0.0 {
            return Err(ViscoelasticError::NonPositiveRelaxationTime);
        }
        let equilibrium = NeoHookean::new(
            instantaneous.lambda() * relaxed_fraction,
            instantaneous.mu() * relaxed_fraction,
            instantaneous.density(),
        )
        .map_err(|_| ViscoelasticError::InvalidRelaxedFraction)?;
        Ok(Self {
            instantaneous,
            equilibrium,
            relaxed_fraction,
            relaxation_time,
        })
    }

    /// Builds a material from Young's modulus, Poisson ratio and density.
    pub fn from_youngs(
        youngs: f64,
        poisson: f64,
        density: f64,
        relaxed_fraction: f64,
        relaxation_time: f64,
    ) -> Result<Self, ViscoelasticError> {
        let instantaneous = NeoHookean::from_youngs(youngs, poisson, density)
            .map_err(|_| ViscoelasticError::InvalidRelaxedFraction)?;
        Self::new(instantaneous, relaxed_fraction, relaxation_time)
    }

    /// The instantaneous elastic law.
    pub fn instantaneous(&self) -> &NeoHookean {
        &self.instantaneous
    }

    /// The long-time equilibrium elastic law, with moduli scaled by `r`.
    pub fn equilibrium(&self) -> &NeoHookean {
        &self.equilibrium
    }

    /// Fraction of the stiffness that survives at long time.
    pub fn relaxed_fraction(&self) -> f64 {
        self.relaxed_fraction
    }

    /// Relaxation time `τ` (s), possibly `INFINITY`.
    pub fn relaxation_time(&self) -> f64 {
        self.relaxation_time
    }

    /// Fraction of the stiffness carried by the relaxing Maxwell branch.
    pub fn maxwell_fraction(&self) -> f64 {
        1.0 - self.relaxed_fraction
    }

    /// Whether the relaxation is switched off (`τ = ∞`): pure elasticity.
    pub fn is_elastic_limit(&self) -> bool {
        !self.relaxation_time.is_finite()
    }

    /// The instantaneous neo-Hookean stress `τ₀(F)`.
    pub fn instantaneous_stress(&self, deformation: &Mat3) -> Option<Mat3> {
        self.instantaneous.kirchhoff_stress(deformation)
    }

    /// The equilibrium neo-Hookean stress `r τ₀(F)`.
    pub fn equilibrium_stress(&self, deformation: &Mat3) -> Option<Mat3> {
        self.equilibrium.kirchhoff_stress(deformation)
    }

    /// The Maxwell-branch target `T(F) = (1 − r) τ₀(F)`.
    pub fn maxwell_target(&self, deformation: &Mat3) -> Option<Mat3> {
        let stress = self.instantaneous.kirchhoff_stress(deformation)?;
        Some(stress.scale(self.maxwell_fraction()))
    }

    /// Kirchhoff stress `τ = r τ₀(F) + q` for the current state.
    ///
    /// In the elastic limit (`τ = ∞`) this returns the instantaneous stress
    /// bit-for-bit, so a viscoelastic body reproduces the elastic path exactly.
    pub fn stress(&self, state: &ViscoelasticState, deformation: &Mat3) -> Option<Mat3> {
        if self.is_elastic_limit() {
            return self.instantaneous.kirchhoff_stress(deformation);
        }
        let equilibrium = self.equilibrium.kirchhoff_stress(deformation)?;
        Some(equilibrium + state.overstress)
    }

    /// Equilibrium elastic energy density `ψ_eq(F)` (J/m³).
    pub fn energy_density(&self, deformation: &Mat3) -> Option<f64> {
        if self.is_elastic_limit() {
            self.instantaneous.energy_density(deformation)
        } else {
            self.equilibrium.energy_density(deformation)
        }
    }
}

/// The viscoelastic history carried by one particle: the Maxwell overstress
/// `q` and the target it was last driven by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViscoelasticState {
    overstress: Mat3,
    previous_target: Mat3,
}

impl ViscoelasticState {
    /// A state at rest, with no overstress.
    pub fn at_rest() -> Self {
        Self {
            overstress: Mat3::ZERO,
            previous_target: Mat3::ZERO,
        }
    }

    /// A state loaded instantaneously to `deformation`: the Maxwell branch is
    /// fully excited, `q = (1 − r) τ₀(F)`.
    pub fn equilibrated(material: &Viscoelastic, deformation: &Mat3) -> Option<Self> {
        let target = material.maxwell_target(deformation)?;
        Some(Self {
            overstress: target,
            previous_target: target,
        })
    }

    /// The Maxwell overstress `q` (Kirchhoff stress, Pa).
    pub fn overstress(&self) -> Mat3 {
        self.overstress
    }

    /// Advances the state to the new deformation over a step `dt`.
    ///
    /// Uses the exact exponential integrator for a piecewise-linear target, so
    /// a fixed deformation decays `q` by exactly `e^{-dt/τ}` each step.
    pub fn advance(&mut self, material: &Viscoelastic, deformation: &Mat3, dt: f64) -> Option<()> {
        let target = material.maxwell_target(deformation)?;
        if material.is_elastic_limit() {
            self.overstress = target;
            self.previous_target = target;
            return Some(());
        }
        let decay = (-dt / material.relaxation_time).exp();
        let gain = if dt == 0.0 {
            1.0
        } else {
            material.relaxation_time / dt * -(-dt / material.relaxation_time).exp_m1()
        };
        self.overstress =
            self.overstress.scale(decay) + (target - self.previous_target).scale(gain);
        self.previous_target = target;
        Some(())
    }
}

/// Per-step audit of a viscoelastic run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViscoelasticReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Particle momentum `Σ m v` (kg·m/s).
    pub momentum: [f64; 3],
    /// Kinetic energy `Σ ½ m |v|²` (J).
    pub kinetic_energy: f64,
    /// Equilibrium elastic energy `Σ V₀ ψ_eq(F)` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Sum of the three energies (J).
    pub total_energy: f64,
    /// Exact total of the particle masses before the scatter (kg).
    pub particle_mass: f64,
    /// Exact total of the masses written to the nodes (kg).
    pub transferred_mass: f64,
    /// Compensated sum of the finalised node masses (kg).
    pub node_mass_total: f64,
}

/// A viscoelastic MPM body: the elastic core driven by the standard linear
/// solid stress instead of the bare neo-Hookean stress.
#[derive(Clone, Debug, PartialEq)]
pub struct ViscoelasticBody {
    grid: crate::grid::NodeGrid,
    material: Viscoelastic,
    particles: Vec<Particle>,
    states: Vec<ViscoelasticState>,
    config: MpmConfig,
    time: f64,
    steps: usize,
    primed: bool,
}

impl ViscoelasticBody {
    /// Assembles a viscoelastic body from the material and initial particles.
    pub fn new(
        geometry: Grid3D,
        material: Viscoelastic,
        particles: Vec<Particle>,
        config: MpmConfig,
    ) -> Result<Self, ViscoelasticError> {
        let mut states = Vec::with_capacity(particles.len());
        for (index, particle) in particles.iter().enumerate() {
            let state = ViscoelasticState::equilibrated(&material, &particle.deformation)
                .ok_or(ViscoelasticError::InvertedParticle(index))?;
            states.push(state);
        }
        Ok(Self {
            grid: crate::grid::NodeGrid::new(geometry),
            material,
            particles,
            states,
            config,
            time: 0.0,
            steps: 0,
            primed: false,
        })
    }

    /// The viscoelastic material.
    pub fn material(&self) -> &Viscoelastic {
        &self.material
    }

    /// The particles.
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Mutable particle access, for initial conditions.
    pub fn particles_mut(&mut self) -> &mut [Particle] {
        &mut self.particles
    }

    /// The per-particle viscoelastic states.
    pub fn states(&self) -> &[ViscoelasticState] {
        &self.states
    }

    /// The run configuration.
    pub fn config(&self) -> &MpmConfig {
        &self.config
    }

    /// Current simulation time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps completed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Total conserved mass (kg), compensated.
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|p| p.mass))
    }

    /// Kinetic, equilibrium elastic, gravitational energy and their sum (J).
    pub fn energies(&self) -> [f64; 4] {
        let mut kinetic = Kahan::new();
        let mut elastic = Kahan::new();
        let mut potential = Kahan::new();
        for particle in &self.particles {
            kinetic.add(particle.kinetic_energy());
            elastic.add(
                self.material
                    .energy_density(&particle.deformation)
                    .unwrap_or(f64::INFINITY)
                    * particle.rest_volume,
            );
            potential.add(-particle.mass * dot(self.config.gravity, particle.position));
        }
        let total = kinetic.value() + elastic.value() + potential.value();
        [kinetic.value(), elastic.value(), potential.value(), total]
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<ViscoelasticReport, ViscoelasticError> {
        self.prime()?;
        let audit = self.scatter()?;
        self.update_grid();
        self.gather()?;
        let dt = self.config.dt;
        for (index, (state, particle)) in self
            .states
            .iter_mut()
            .zip(self.particles.iter())
            .enumerate()
        {
            state
                .advance(&self.material, &particle.deformation, dt)
                .ok_or(ViscoelasticError::NonFiniteState(index))?;
        }
        self.time += dt;
        self.steps += 1;
        Ok(self.report(audit))
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<ViscoelasticReport, ViscoelasticError> {
        let mut last = self.report(self.preview_audit());
        for _ in 0..steps {
            last = self.step()?;
        }
        Ok(last)
    }

    fn preview_audit(&self) -> ScatterAudit {
        let particle_mass = Kahan::sum_of(self.particles.iter().map(|p| p.mass));
        ScatterAudit {
            particle_mass,
            transferred_mass: particle_mass,
            node_mass_total: particle_mass,
            particle_momentum: [0.0; 3],
        }
    }

    fn prime(&mut self) -> Result<(), ViscoelasticError> {
        if self.primed {
            return Ok(());
        }
        self.scatter()?;
        let acceleration = self.node_acceleration();
        let dt = self.config.dt;
        for particle in &mut self.particles {
            let stencil = transfer::stencil(&self.grid, particle.position);
            let mut gathered = [0.0; 3];
            for (slot, weight) in stencil.weights.iter().enumerate() {
                let node_acceleration = acceleration[stencil.nodes[slot]];
                for (component, value) in gathered.iter_mut().zip(node_acceleration) {
                    *component += weight * value;
                }
            }
            for (component, value) in particle.velocity.iter_mut().zip(gathered) {
                *component -= 0.5 * dt * value;
            }
        }
        self.primed = true;
        Ok(())
    }

    fn node_acceleration(&self) -> Vec<[f64; 3]> {
        let gravity = self.config.gravity;
        (0..self.grid.node_count())
            .map(|node| {
                let mass = self.grid.mass(node);
                if mass > 0.0 {
                    let force = self.grid.force(node);
                    [
                        force[0] / mass + gravity[0],
                        force[1] / mass + gravity[1],
                        force[2] / mass + gravity[2],
                    ]
                } else {
                    [0.0; 3]
                }
            })
            .collect()
    }

    /// Reuses the exact mass/momentum scatter, then replaces the force with the
    /// viscoelastic Kirchhoff stress `r τ₀(F) + q`.
    fn scatter(&mut self) -> Result<ScatterAudit, ViscoelasticError> {
        let audit = transfer::scatter(
            &self.particles,
            &mut self.grid,
            &self.material.instantaneous,
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            ViscoelasticError::InvertedParticle(index)
        })?;
        for node in 0..self.grid.node_count() {
            *self.grid.force_mut(node) = [0.0; 3];
        }
        for (index, (particle, state)) in self.particles.iter().zip(&self.states).enumerate() {
            let stress = self
                .material
                .stress(state, &particle.deformation)
                .ok_or(ViscoelasticError::InvertedParticle(index))?;
            let stencil = transfer::stencil(&self.grid, particle.position);
            for slot in 0..transfer::STENCIL {
                let traction = stress.mul_vec(stencil.gradients[slot]);
                let force = self.grid.force_mut(stencil.nodes[slot]);
                for (component, value) in force.iter_mut().zip(traction) {
                    *component -= particle.rest_volume * value;
                }
            }
        }
        Ok(audit)
    }

    fn update_grid(&mut self) {
        let dt = self.config.dt;
        for node in 0..self.grid.node_count() {
            let mass = self.grid.mass(node);
            let velocity = if mass > 0.0 {
                let momentum = self.grid.momentum(node);
                let force = self.grid.force(node);
                let mut value = [0.0; 3];
                for (axis, component) in value.iter_mut().enumerate() {
                    *component =
                        (momentum[axis] + dt * force[axis]) / mass + dt * self.config.gravity[axis];
                }
                value
            } else {
                [0.0; 3]
            };
            *self.grid.velocity_mut(node) = velocity;
        }
        self.grid.apply_walls(&self.config.walls);
    }

    fn gather(&mut self) -> Result<(), ViscoelasticError> {
        transfer::gather(
            &mut self.particles,
            &self.grid,
            self.config.dt,
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            ViscoelasticError::InvertedParticle(index)
        })?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|p| !p.position.iter().all(|value| value.is_finite()))
        {
            return Err(ViscoelasticError::NonFiniteState(index));
        }
        Ok(())
    }

    fn report(&self, audit: ScatterAudit) -> ViscoelasticReport {
        let [kinetic, elastic, gravitational, total] = self.energies();
        let mut momentum = [0.0; 3];
        for (axis, value) in momentum.iter_mut().enumerate() {
            *value = Kahan::sum_of(self.particles.iter().map(|p| p.mass * p.velocity[axis]));
        }
        ViscoelasticReport {
            step: self.steps,
            time: self.time,
            momentum,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            gravitational_energy: gravitational,
            total_energy: total,
            particle_mass: audit.particle_mass,
            transferred_mass: audit.transferred_mass,
            node_mass_total: audit.node_mass_total,
        }
    }

    /// Largest particle speed (m/s).
    pub fn max_speed(&self) -> f64 {
        self.particles
            .iter()
            .map(|particle| norm(particle.velocity))
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::{Viscoelastic, ViscoelasticError, ViscoelasticState};
    use crate::mat3::Mat3;

    fn material() -> Viscoelastic {
        Viscoelastic::from_youngs(1.0e4, 0.3, 1000.0, 0.5, 0.05).unwrap()
    }

    #[test]
    fn rejects_invalid_parameters() {
        let instant = crate::material::NeoHookean::from_youngs(1.0e4, 0.3, 1000.0).unwrap();
        assert_eq!(
            Viscoelastic::new(instant, 0.0, 1.0),
            Err(ViscoelasticError::InvalidRelaxedFraction)
        );
        assert_eq!(
            Viscoelastic::new(instant, 1.5, 1.0),
            Err(ViscoelasticError::InvalidRelaxedFraction)
        );
        assert_eq!(
            Viscoelastic::new(instant, 0.5, 0.0),
            Err(ViscoelasticError::NonPositiveRelaxationTime)
        );
        assert_eq!(
            Viscoelastic::new(instant, 0.5, -1.0),
            Err(ViscoelasticError::NonPositiveRelaxationTime)
        );
    }

    #[test]
    fn stress_relaxes_exponentially_at_fixed_strain() {
        let material = material();
        let deformation = Mat3::diag([1.001, 1.0 - 0.3 * 0.001, 1.0 - 0.3 * 0.001]);
        let mut state = ViscoelasticState::equilibrated(&material, &deformation).unwrap();
        let initial = material.stress(&state, &deformation).unwrap();
        let equilibrium = material.equilibrium_stress(&deformation).unwrap();
        let overstress = initial.rows[0][0] - equilibrium.rows[0][0];
        assert!(overstress > 0.0);
        let dt = 0.001;
        let steps = 200;
        let mut worst: f64 = 0.0;
        for step in 1..=steps {
            state.advance(&material, &deformation, dt).unwrap();
            let stress = material.stress(&state, &deformation).unwrap();
            let expected = overstress * (-(step as f64) * dt / 0.05).exp();
            let actual = stress.rows[0][0] - equilibrium.rows[0][0];
            worst = worst.max((actual - expected).abs() / expected.abs());
        }
        assert!(
            worst < 0.02,
            "relaxation deviates from exp(-t/tau) by {:.4}%",
            100.0 * worst
        );
    }

    #[test]
    fn infinite_relaxation_time_is_exactly_elastic() {
        let instantaneous = crate::material::NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
        let material = Viscoelastic::new(instantaneous, 0.5, f64::INFINITY).unwrap();
        assert!(material.is_elastic_limit());
        let deformation =
            Mat3::from_rows([[1.01, 0.002, 0.0], [0.0, 0.995, 0.001], [0.0, 0.0, 1.0]]);
        let mut state = ViscoelasticState::equilibrated(&material, &deformation).unwrap();
        state.advance(&material, &deformation, 0.01).unwrap();
        assert_eq!(
            material.stress(&state, &deformation),
            instantaneous.kirchhoff_stress(&deformation)
        );
    }

    #[test]
    fn tiny_step_avoids_exp_cancellation_in_overstress_gain() {
        let instantaneous = crate::material::NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
        let material = Viscoelastic::new(instantaneous, 0.5, 1.0).unwrap();
        let deformation = Mat3::diag([1.01, 0.995, 0.995]);
        let target = material.maxwell_target(&deformation).unwrap();
        let mut state = ViscoelasticState::at_rest();
        let dt = 1.0e-18;
        state.advance(&material, &deformation, dt).unwrap();
        let ratio = state.overstress().rows[0][0] / target.rows[0][0];
        assert!((ratio - 1.0).abs() < 1.0e-12, "gain ratio={ratio}");
    }
}
