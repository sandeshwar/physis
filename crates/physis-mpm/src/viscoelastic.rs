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
//! ## Finite-strain objective standard linear solid
//!
//! A fraction `r ∈ (0, 1]` of the stiffness is an equilibrium [`NeoHookean`]
//! spring in parallel with a Maxwell branch of relaxation time `τ`. The Maxwell
//! branch is a spring with the remaining stiffness `1 − r` in series with a
//! dashpot. Its elastic state is stored in the **reference/body frame** as the
//! elastic Green–Lagrange strain `E_e = E − E_v`, where
//! `E = ½(FᵀF − I)` is the total Green–Lagrange strain and `E_v` the viscous
//! strain. The free energy is
//!
//! ```text
//! ψ(F, E_e) = r ψ₀(F) + (1 − r) [½ λ (tr E_e)² + μ tr(E_e²)]
//! ```
//!
//! with `ψ₀` the instantaneous neo-Hookean energy. The equilibrium branch is
//! neo-Hookean; the Maxwell spring is St. Venant–Kirchhoff so its energy is
//! exactly quadratic in the stored strain. The Kirchhoff stress is the
//! work-conjugate sum
//!
//! ```text
//! τ = r τ₀(F) + F S Fᵀ,   S = (1 − r) C : E_e,
//! ```
//!
//! where `C` is the isotropic elastic tensor with the instantaneous Lamé
//! moduli and `S` is the Maxwell second Piola stress. The viscous flow is
//! `Ė_v = E_e / τ`, i.e. `Ė_e = Ė − E_e/τ`, so at fixed deformation the elastic
//! strain and overstress decay exactly exponentially,
//! `E_e(t) = E_e(0) e^{-t/τ}`, toward the equilibrium stress `r τ₀(F)`.
//! Because `E_e` lives in the reference configuration, a rigid rotation
//! `F → R F` leaves it unchanged and rotates the stress as `R τ Rᵀ`: the
//! update is objective under finite rotation. The stress power decomposes as
//!
//! ```text
//! τ : L = dψ/dt + D,   D = (1 − r)/τ [λ (tr E_e)² + 2 μ tr(E_e²)] = 2 ψ_m / τ ≥ 0,
//! ```
//!
//! so the Maxwell free energy `ψ_m` and the viscous dissipation `∫ D dt` form a
//! consistent pair. The solver reports both (`elastic_energy` is their sum).
//!
//! The elastic strain is integrated with the exact exponential integrator for a
//! piecewise-linear `E(t)`:
//!
//! ```text
//! E_e^{n+1} = e^{-dt/τ} E_e^n + (τ/dt)(1 − e^{-dt/τ})(E_{n+1} − E_n)
//! ```
//!
//! so fixed-strain relaxation is exponential to machine precision rather than
//! to first order in `dt`, and the dissipation increment is evaluated from the
//! exact integral of `S : Ė` over the step minus the stored-energy change.
//! The `τ → ∞` limit is elastic: no relaxation happens and the stress, energy
//! and trajectory are bit-identical to the undamped [`NeoHookean`] solver.
//!
//! The particle velocity reported by the solver is the staggered (shadow)
//! velocity at `time − dt/2`; reports carry `velocity_time` and the total
//! energy is the consistent leapfrog shadow energy (see [`crate::solver`]).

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

    /// Maxwell second Piola stress `S = (1 − r) C : E_e` for elastic strain
    /// `E_e` in the reference frame.
    pub(crate) fn maxwell_second_piola(&self, elastic: &Mat3) -> Mat3 {
        let mf = self.maxwell_fraction();
        let lambda = self.instantaneous.lambda();
        let mu = self.instantaneous.mu();
        Mat3::IDENTITY.scale(mf * lambda * elastic.trace()) + elastic.scale(mf * 2.0 * mu)
    }

    /// Pulls the Maxwell second Piola stress to the spatial frame,
    /// `q = F S Fᵀ`.
    pub(crate) fn spatial_overstress(&self, deformation: &Mat3, second: &Mat3) -> Mat3 {
        *deformation * *second * deformation.transpose()
    }

    /// The instantaneous Maxwell overstress `q = (1 − r) F C : E(F) Fᵀ` that a
    /// step from rest to `deformation` produces.
    pub fn maxwell_target(&self, deformation: &Mat3) -> Option<Mat3> {
        let strain = green_lagrange_strain(deformation);
        let second = self.maxwell_second_piola(&strain);
        Some(self.spatial_overstress(deformation, &second))
    }

    /// Kirchhoff stress `τ = r τ₀(F) + F S Fᵀ` for the current state.
    ///
    /// In the elastic limit (`τ = ∞`) this returns the instantaneous stress
    /// bit-for-bit, so a viscoelastic body reproduces the elastic path exactly.
    pub fn stress(&self, state: &ViscoelasticState, deformation: &Mat3) -> Option<Mat3> {
        if self.is_elastic_limit() {
            return self.instantaneous.kirchhoff_stress(deformation);
        }
        let equilibrium = self.equilibrium.kirchhoff_stress(deformation)?;
        let second = self.maxwell_second_piola(&state.elastic_strain);
        Some(equilibrium + self.spatial_overstress(deformation, &second))
    }

    /// Equilibrium elastic energy density `ψ_eq(F)` (J/m³); in the elastic
    /// limit this is the full instantaneous neo-Hookean energy.
    pub fn energy_density(&self, deformation: &Mat3) -> Option<f64> {
        if self.is_elastic_limit() {
            self.instantaneous.energy_density(deformation)
        } else {
            self.equilibrium.energy_density(deformation)
        }
    }

    /// Equilibrium-branch stored energy density `ψ_eq(F)` (J/m³).
    pub fn equilibrium_energy_density(&self, deformation: &Mat3) -> Option<f64> {
        if self.is_elastic_limit() {
            self.instantaneous.energy_density(deformation)
        } else {
            self.equilibrium.energy_density(deformation)
        }
    }

    /// Maxwell-branch stored free energy density `ψ_m(E_e)` (J/m³).
    pub fn maxwell_energy_density(&self, state: &ViscoelasticState) -> f64 {
        if self.is_elastic_limit() {
            return 0.0;
        }
        let strain = &state.elastic_strain;
        let mf = self.maxwell_fraction();
        let lambda = self.instantaneous.lambda();
        let mu = self.instantaneous.mu();
        mf * (0.5 * lambda * strain.trace() * strain.trace() + mu * (*strain * *strain).trace())
    }

    /// Total stored free energy density `ψ_eq(F) + ψ_m(E_e)` (J/m³).
    pub fn total_energy_density(
        &self,
        state: &ViscoelasticState,
        deformation: &Mat3,
    ) -> Option<f64> {
        Some(self.equilibrium_energy_density(deformation)? + self.maxwell_energy_density(state))
    }

    /// Advances the Maxwell history from `previous_strain` to `next_strain`,
    /// returning `(new_elastic_strain, dissipation_per_reference_volume)`.
    ///
    /// Uses the exact exponential integrator for piecewise-linear `E(t)` and
    /// evaluates the viscous work from the exact time integral of `S : Ė`.
    fn advance_elastic_strain(
        &self,
        elastic: &Mat3,
        previous: &Mat3,
        next: &Mat3,
        dt: f64,
    ) -> (Mat3, f64) {
        let delta = *next - *previous;
        let x = dt / self.relaxation_time;
        let (decay, one_minus_decay, gain, one_minus_gain) = if x == 0.0 {
            (1.0, 0.0, 1.0, 0.0)
        } else {
            let decay = (-x).exp();
            let expm1 = (-x).exp_m1();
            let one_minus_decay = -expm1;
            let gain = one_minus_decay / x;
            // `1 − gain = (x + (e^{-x} − 1)) / x`, accurate for tiny `x`.
            let one_minus_gain = (x + expm1) / x;
            (decay, one_minus_decay, gain, one_minus_gain)
        };
        let next_elastic = elastic.scale(decay) + delta.scale(gain);
        let lambda = self.instantaneous.lambda();
        let mu = self.instantaneous.mu();
        let mf = self.maxwell_fraction();
        let energy = |strain: &Mat3| {
            mf * (0.5 * lambda * strain.trace() * strain.trace() + mu * (*strain * *strain).trace())
        };
        let average = if x == 0.0 {
            (*elastic + next_elastic).scale(0.5)
        } else {
            // (1/dt) ∫₀^dt E_e(s) ds
            (delta.scale(one_minus_gain) + elastic.scale(one_minus_decay)).scale(1.0 / x)
        };
        let work = mf * elastic_quadratic(lambda, mu, &delta, &average);
        let dissipation = work - (energy(&next_elastic) - energy(elastic));
        (next_elastic, dissipation)
    }

    /// Advances the internal state by one step and returns the viscous
    /// dissipation increment per unit reference volume (J/m³).
    pub(crate) fn advance_state(
        &self,
        state: &mut ViscoelasticState,
        deformation: &Mat3,
        dt: f64,
    ) -> Option<f64> {
        let strain = green_lagrange_strain(deformation);
        let (next_elastic, dissipation) = if self.is_elastic_limit() {
            (strain, 0.0)
        } else {
            self.advance_elastic_strain(&state.elastic_strain, &state.previous_strain, &strain, dt)
        };
        state.elastic_strain = next_elastic;
        state.previous_strain = strain;
        let second = self.maxwell_second_piola(&next_elastic);
        state.overstress = self.spatial_overstress(deformation, &second);
        Some(dissipation)
    }
}

/// Green–Lagrange strain `E = ½(Fᵀ F − I)` in the reference frame.
fn green_lagrange_strain(deformation: &Mat3) -> Mat3 {
    let cauchy = deformation.transpose() * *deformation;
    (cauchy - Mat3::IDENTITY).scale(0.5)
}

/// Isotropic elastic quadratic form `Q(A, B) = λ tr A tr B + 2 μ tr(A B)`.
fn elastic_quadratic(lambda: f64, mu: f64, a: &Mat3, b: &Mat3) -> f64 {
    lambda * a.trace() * b.trace() + 2.0 * mu * (*a * *b).trace()
}

/// The viscoelastic history carried by one particle: the Maxwell elastic
/// strain in the reference frame and the cached spatial overstress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViscoelasticState {
    elastic_strain: Mat3,
    previous_strain: Mat3,
    overstress: Mat3,
}

impl ViscoelasticState {
    /// A state at rest, with no overstress.
    pub fn at_rest() -> Self {
        Self {
            elastic_strain: Mat3::ZERO,
            previous_strain: Mat3::ZERO,
            overstress: Mat3::ZERO,
        }
    }

    /// A state loaded instantaneously to `deformation`: the Maxwell branch is
    /// fully excited, `E_e = E(F)` and `q = (1 − r) F C : E(F) Fᵀ`.
    pub fn equilibrated(material: &Viscoelastic, deformation: &Mat3) -> Option<Self> {
        let strain = green_lagrange_strain(deformation);
        let second = material.maxwell_second_piola(&strain);
        let overstress = material.spatial_overstress(deformation, &second);
        Some(Self {
            elastic_strain: strain,
            previous_strain: strain,
            overstress,
        })
    }

    /// The Maxwell elastic Green–Lagrange strain `E_e` in the reference frame.
    pub fn elastic_strain(&self) -> Mat3 {
        self.elastic_strain
    }

    /// The Maxwell overstress `q` (Kirchhoff stress, Pa) at the last
    /// deformation applied to this state.
    pub fn overstress(&self) -> Mat3 {
        self.overstress
    }

    /// The Maxwell overstress `q = F S Fᵀ` at an arbitrary deformation, using
    /// the stored reference-frame elastic strain.
    pub fn overstress_at(&self, material: &Viscoelastic, deformation: &Mat3) -> Option<Mat3> {
        let second = material.maxwell_second_piola(&self.elastic_strain);
        Some(material.spatial_overstress(deformation, &second))
    }

    /// Advances the state to the new deformation over a step `dt`.
    ///
    /// Uses the exact exponential integrator for piecewise-linear `E(t)`, so a
    /// fixed deformation decays the overstress by exactly `e^{-dt/τ}` each
    /// step. Returns the viscous dissipation increment per unit reference
    /// volume (J/m³).
    pub fn advance_with_dissipation(
        &mut self,
        material: &Viscoelastic,
        deformation: &Mat3,
        dt: f64,
    ) -> Option<f64> {
        material.advance_state(self, deformation, dt)
    }

    /// Advances the state to the new deformation over a step `dt`.
    pub fn advance(&mut self, material: &Viscoelastic, deformation: &Mat3, dt: f64) -> Option<()> {
        self.advance_with_dissipation(material, deformation, dt)
            .map(|_| ())
    }
}

/// Per-step audit of a viscoelastic run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViscoelasticReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Time at which the reported particle velocity, momentum and kinetic
    /// energy are evaluated (s): `time − dt/2` after a step, `time` before the
    /// first step (the leapfrog shadow velocity).
    pub velocity_time: f64,
    /// Particle momentum `Σ m v` (kg·m/s).
    pub momentum: [f64; 3],
    /// Shadow kinetic energy `Σ ½ m |v|²` at `velocity_time` (J).
    pub kinetic_energy: f64,
    /// Total stored elastic free energy, equilibrium plus Maxwell,
    /// `Σ V₀ (ψ_eq(F) + ψ_m(E_e))` (J).
    pub elastic_energy: f64,
    /// Equilibrium-branch stored energy `Σ V₀ ψ_eq(F)` (J).
    pub equilibrium_energy: f64,
    /// Maxwell-branch stored free energy `Σ V₀ ψ_m(E_e)` (J).
    pub maxwell_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Accumulated viscous dissipation `Σ ∫ D V₀ dt` (J).
    pub dissipated: f64,
    /// Consistent leapfrog shadow total energy,
    /// `K(v^{n+1/2}) + ½(ψ^n + ψ^{n+1}) + ½(V_g^n + V_g^{n+1})` (J), with
    /// `ψ = ψ_eq + ψ_m`. This is the conserved diagnostic; the instantaneous
    /// sum is `kinetic_energy + elastic_energy + gravitational_energy`.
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
    velocity_time: f64,
    steps: usize,
    primed: bool,
    dissipated: f64,
    energy_before_elastic: f64,
    energy_before_potential: f64,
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
        let mut body = Self {
            grid: crate::grid::NodeGrid::new(geometry),
            material,
            particles,
            states,
            config,
            time: 0.0,
            velocity_time: 0.0,
            steps: 0,
            primed: false,
            dissipated: 0.0,
            energy_before_elastic: 0.0,
            energy_before_potential: 0.0,
        };
        let (stored, potential) = body.stored_and_potential();
        body.energy_before_elastic = stored;
        body.energy_before_potential = potential;
        Ok(body)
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

    /// Time at which the reported particle velocity and kinetic energy are
    /// evaluated (s): `time − dt/2` after a step, `time` before the first step.
    pub fn velocity_time(&self) -> f64 {
        self.velocity_time
    }

    /// Steps completed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Total conserved mass (kg), compensated.
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|p| p.mass))
    }

    /// Kinetic, total stored free energy (equilibrium plus Maxwell),
    /// gravitational energy and their conserved shadow sum (J).
    pub fn energies(&self) -> [f64; 4] {
        let (kinetic, equilibrium, maxwell, potential) = self.energy_components();
        let elastic = equilibrium + maxwell;
        let total = kinetic
            + 0.5 * (self.energy_before_elastic + elastic)
            + 0.5 * (self.energy_before_potential + potential);
        [kinetic, elastic, potential, total]
    }

    /// Equilibrium, Maxwell and total stored free energy (J).
    pub fn stored_energies(&self) -> [f64; 3] {
        let (_, equilibrium, maxwell, _) = self.energy_components();
        [equilibrium, maxwell, equilibrium + maxwell]
    }

    /// Accumulated viscous dissipation (J).
    pub fn dissipated(&self) -> f64 {
        self.dissipated
    }

    /// Kinetic, equilibrium, Maxwell and gravitational energies (J).
    fn energy_components(&self) -> (f64, f64, f64, f64) {
        let mut kinetic = Kahan::new();
        let mut equilibrium = Kahan::new();
        let mut maxwell = Kahan::new();
        let mut potential = Kahan::new();
        for (particle, state) in self.particles.iter().zip(&self.states) {
            kinetic.add(particle.kinetic_energy());
            equilibrium.add(
                self.material
                    .equilibrium_energy_density(&particle.deformation)
                    .unwrap_or(f64::INFINITY)
                    * particle.rest_volume,
            );
            maxwell.add(self.material.maxwell_energy_density(state) * particle.rest_volume);
            potential.add(-particle.mass * dot(self.config.gravity, particle.position));
        }
        (
            kinetic.value(),
            equilibrium.value(),
            maxwell.value(),
            potential.value(),
        )
    }

    /// Stored free energy and gravitational potential at the current state (J).
    fn stored_and_potential(&self) -> (f64, f64) {
        let (_, equilibrium, maxwell, potential) = self.energy_components();
        (equilibrium + maxwell, potential)
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<ViscoelasticReport, ViscoelasticError> {
        let (before_stored, before_potential) = self.stored_and_potential();
        self.energy_before_elastic = before_stored;
        self.energy_before_potential = before_potential;
        self.prime()?;
        let audit = self.scatter()?;
        self.update_grid();
        self.gather()?;
        let dt = self.config.dt;
        let mut dissipation = Kahan::new();
        dissipation.add(self.dissipated);
        for (index, (state, particle)) in self
            .states
            .iter_mut()
            .zip(self.particles.iter())
            .enumerate()
        {
            let increment = state
                .advance_with_dissipation(&self.material, &particle.deformation, dt)
                .ok_or(ViscoelasticError::NonFiniteState(index))?;
            if !increment.is_finite() {
                return Err(ViscoelasticError::NonFiniteState(index));
            }
            dissipation.add(increment * particle.rest_volume);
        }
        self.dissipated = dissipation.value();
        self.time += dt;
        self.steps += 1;
        self.velocity_time = self.time - 0.5 * dt;
        Ok(self.report_with_audit(audit))
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<ViscoelasticReport, ViscoelasticError> {
        let mut last = self.report_with_audit(self.preview_audit());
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
        self.velocity_time = self.time - 0.5 * dt;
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

    /// Snapshot of the current state without advancing time.
    pub fn report(&self) -> ViscoelasticReport {
        self.report_with_audit(self.preview_audit())
    }

    fn report_with_audit(&self, audit: ScatterAudit) -> ViscoelasticReport {
        let (kinetic, equilibrium, maxwell, gravitational) = self.energy_components();
        let elastic = equilibrium + maxwell;
        let total = kinetic
            + 0.5 * (self.energy_before_elastic + elastic)
            + 0.5 * (self.energy_before_potential + gravitational);
        let mut momentum = [0.0; 3];
        for (axis, value) in momentum.iter_mut().enumerate() {
            *value = Kahan::sum_of(self.particles.iter().map(|p| p.mass * p.velocity[axis]));
        }
        ViscoelasticReport {
            step: self.steps,
            time: self.time,
            velocity_time: self.velocity_time,
            momentum,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            equilibrium_energy: equilibrium,
            maxwell_energy: maxwell,
            gravitational_energy: gravitational,
            dissipated: self.dissipated,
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

    #[test]
    fn fixed_strain_free_energy_drop_equals_viscous_dissipation() {
        let material = material();
        let deformation = Mat3::diag([1.02, 0.994, 0.994]);
        let equilibrated = ViscoelasticState::equilibrated(&material, &deformation).unwrap();
        for dt in [1.0e-4, 1.0e-3, 1.0e-2, 0.1, 1.0, 10.0] {
            let mut state = equilibrated;
            let before = material.total_energy_density(&state, &deformation).unwrap();
            let dissipated = state
                .advance_with_dissipation(&material, &deformation, dt)
                .unwrap();
            let after = material.total_energy_density(&state, &deformation).unwrap();
            assert!(before > 0.0);
            assert!(dissipated >= 0.0);
            assert!(
                (before - after - dissipated).abs() <= 1e-12 * before,
                "dt={dt}: free-energy drop {:.6e} != dissipation {:.6e}",
                before - after,
                dissipated
            );
        }
    }
}
