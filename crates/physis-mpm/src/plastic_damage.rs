//! Combined J2 plasticity and scalar tensile damage for MPM.
//!
//! [`crate::plasticity`] and [`crate::damage`] model inelasticity and fracture
//! separately. A soft tissue can do both: it yields, and it tears. This module
//! keeps one history for each mechanism at every material point and one shared
//! energy ledger.
//!
//! ## Constitutive coupling
//!
//! The multiplicative plastic split `F = F_e F_p` and the return map are
//! [`J2Plasticity`]'s, applied to the effective stress `τ₀ = τ(F_e)` that the
//! undamaged part of the section carries (Lemaitre's strain equivalence).
//! Scalar damage then degrades that stress isotropically,
//!
//! ```text
//! τ(F, F_p, d) = (1 − d) τ₀(F_e),
//! ψ(F, F_p, d) = (1 − d) ψ₀(F_e),
//! ```
//!
//! so the effective stress obeys `q(τ₀) ≤ σ_y + H α` and the stress the
//! material carries obeys `q(τ) ≤ (1 − d)(σ_y + H α)`: a damaged material
//! yields at a lower load but at the same strain. The factor enters once. At
//! `d = 0` the model reduces exactly to [`J2Plasticity`], and at `α = 0` it
//! reduces exactly to the scalar damage law.
//!
//! The damage `d` is driven by the energy-equivalent elastic tensile strain
//! ([`equivalent_tensile_strain`] of `F_e`) so plastic flow does not itself
//! open a crack. [`PlasticDamage::update`] applies the softening law of
//! [`FractureParams`] to one uniformly strained point. [`PlasticDamageBody`]
//! solves the damage of all its points together ([`crate::damage`]), so a crack
//! dissipates `G_c A` in damage.
//!
//! ## Shared energy ledger
//!
//! The mechanical balance is
//!
//! ```text
//! K + ψ(F_e, d) + D_p + D_d = initial + W_ext,
//! ```
//!
//! where the two dissipation terms are the physical (degraded) plastic work and
//! the elastic energy released by damage,
//!
//! ```text
//! ΔD_p = (1 − d) (σ_y + H α) Δα,
//! ΔD_d = ψ₀(F_e) Δd.
//! ```
//!
//! The `(1 − d)` in `ΔD_p` is the degradation of the effective plastic work
//! `τ₀ : L_p`. At `d = 0` the plastic ledger is [`J2Plasticity`]'s and at `α = 0` the damage ledger is
//! [`crate::damage::FractureParams`]'s.
//!
//! [`PlasticDamageReport::dissipated`] is `D_p + D_d`, the sum the CLI reports.

use physis_discir::Grid3D;

use crate::crack::{BROKEN, CrackField};
use crate::damage::{FractureParams, apply_grips, equivalent_tensile_strain};
use crate::grid::NodeGrid;
use crate::mat3::{Mat3, dot, norm};
use crate::particle::Particle;
use crate::plasticity::{J2Plasticity, PlasticState, PlasticityError};
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit};

/// A J2 elastoplastic solid degraded by scalar tensile damage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticDamage {
    plastic: J2Plasticity,
    fracture: FractureParams,
}

impl PlasticDamage {
    /// Builds a combined model from a validated plastic law and a fracture law.
    pub fn new(plastic: J2Plasticity, fracture: FractureParams) -> Self {
        Self { plastic, fracture }
    }

    /// The underlying J2 plastic law.
    pub fn plastic(&self) -> &J2Plasticity {
        &self.plastic
    }

    /// The scalar damage law.
    pub fn fracture(&self) -> &FractureParams {
        &self.fracture
    }

    /// Degraded Kirchhoff stress at the current history, without advancing it.
    pub fn stress(
        &self,
        state: &PlasticState,
        damage: &PlasticDamageState,
        deformation: &Mat3,
    ) -> Option<Mat3> {
        let undamaged = self.plastic.stress(state, deformation)?;
        Some(undamaged.scale((1.0 - damage.damage).max(0.0)))
    }

    /// Degraded stored elastic energy density `(1 − d) ψ₀(F_e)` (J/m³).
    pub fn stored_energy_density(
        &self,
        state: &PlasticState,
        damage: f64,
        deformation: &Mat3,
    ) -> Option<f64> {
        let undamaged = self.plastic.stored_energy_density(state, deformation)?;
        Some((1.0 - damage).max(0.0) * undamaged)
    }

    /// Current softened yield stress `(1 − d)(σ_y + H α)` (Pa): the largest
    /// equivalent of the degraded stress [`Self::stress`] returns.
    pub fn current_yield_stress(&self, state: &PlasticState, damage: &PlasticDamageState) -> f64 {
        (1.0 - damage.damage).max(0.0) * self.plastic.current_yield_stress(state)
    }

    /// Advances one material point: plastic return map on the effective
    /// stress, then damage driven by the resulting elastic stretch, then the
    /// degraded stress.
    ///
    /// Both histories are committed to `state` and `damage`. Returns `None` if
    /// the deformation or elastic distortion is not invertible.
    pub fn update(
        &self,
        state: &mut PlasticState,
        damage: &mut PlasticDamageState,
        deformation: &Mat3,
    ) -> Option<PlasticDamageUpdate> {
        let plastic = self.plastic.return_map(state, deformation)?;
        let strain =
            equivalent_tensile_strain(self.plastic.elastic(), &plastic.elastic_deformation);
        let peak = damage.peak_strain.max(strain);
        let previous = damage.damage;
        let next = self.fracture.damage(peak).max(previous).clamp(0.0, 1.0);
        let elastic_energy = self
            .plastic
            .elastic()
            .energy_density(&plastic.elastic_deformation)?;
        let degradation = (1.0 - next).max(0.0);
        let stress = plastic.stress.scale(degradation);
        damage.peak_strain = peak;
        damage.damage = next;
        Some(PlasticDamageUpdate {
            stress,
            elastic_deformation: plastic.elastic_deformation,
            yielded: plastic.yielded,
            delta_alpha: plastic.delta_alpha,
            damage: next,
            plastic_dissipation: degradation * plastic.plastic_dissipation,
            damage_dissipation: elastic_energy * (next - previous),
        })
    }
}

/// Per-particle damage history: the current damage and its driving peak strain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticDamageState {
    /// Scalar damage `d ∈ [0, 1]`.
    pub damage: f64,
    /// Irreversible maximum elastic tensile strain `κ = max ε_eq`.
    pub peak_strain: f64,
}

impl PlasticDamageState {
    /// A virgin state: `d = 0` and `κ = 0`.
    pub fn virgin() -> Self {
        Self {
            damage: 0.0,
            peak_strain: 0.0,
        }
    }
}

impl Default for PlasticDamageState {
    fn default() -> Self {
        Self::virgin()
    }
}

/// What one combined constitutive update produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticDamageUpdate {
    /// Degraded Kirchhoff stress `(1 − d) τ₀` (Pa).
    pub stress: Mat3,
    /// Elastic distortion `F_e = F F_p⁻¹`.
    pub elastic_deformation: Mat3,
    /// Whether any plastic flow occurred.
    pub yielded: bool,
    /// Equivalent plastic strain increment `Δα`.
    pub delta_alpha: f64,
    /// Damage after the update, `d ∈ [0, 1]`.
    pub damage: f64,
    /// Degraded plastic work dissipated per unit reference volume (J/m³).
    pub plastic_dissipation: f64,
    /// Elastic energy released by the damage increment per unit volume (J/m³).
    pub damage_dissipation: f64,
}

/// Run configuration for the combined plastic-damage solver.
pub type PlasticDamageConfig = crate::plasticity::PlasticConfig;

/// Per-step audit of a plastic-damage run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticDamageReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Time at which the reported particle velocity, kinetic energy and
    /// `max_speed` are evaluated (s): `time − dt/2` after a step, `time` before
    /// the first step (the leapfrog shadow velocity).
    pub velocity_time: f64,
    /// Mean degraded axial stress along the loading axis (Pa).
    pub mean_axial_stress: f64,
    /// Largest degraded axial stress along the loading axis (Pa).
    pub max_axial_stress: f64,
    /// Mean von Mises equivalent of the degraded stress (Pa).
    pub mean_equivalent_stress: f64,
    /// Kinetic energy `Σ ½ m |v|²` (J).
    pub kinetic_energy: f64,
    /// Stored elastic energy `Σ (1 − d) ψ₀(F_e) V₀` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Accumulated internal dissipation `D_p + D_d` (J).
    pub dissipated: f64,
    /// Accumulated degraded plastic work `D_p` (J).
    pub plastic_dissipation: f64,
    /// Accumulated energy released by damage `D_d` (J).
    pub damage_dissipation: f64,
    /// Accumulated grip kinetic-energy change `Σ ½ m (target² − v_nat²)` (J).
    pub grip_kinetic_work: f64,
    /// Accumulated grip override work `Σ ½ m (target − v_nat)²` (J).
    pub grip_override_work: f64,
    /// Gross external work done by the grips, `Σ m (target − v_nat) target` (J),
    /// equal to `grip_kinetic_work + grip_override_work`.
    pub external_work: f64,
    /// Mean equivalent plastic strain over the body.
    pub mean_plastic_strain: f64,
    /// Largest equivalent plastic strain of any particle.
    pub max_plastic_strain: f64,
    /// Mean damage over the body.
    pub mean_damage: f64,
    /// Fraction of particles with `d ≥ 0.999`.
    pub broken_fraction: f64,
    /// Largest particle speed (m/s).
    pub max_speed: f64,
    /// Compensated total mass (kg).
    pub mass: f64,
}

/// A combined J2 plastic and scalar-damaging MPM body.
#[derive(Clone, Debug, PartialEq)]
pub struct PlasticDamageBody {
    grid: NodeGrid,
    material: PlasticDamage,
    particles: Vec<Particle>,
    states: Vec<PlasticState>,
    damage_states: Vec<PlasticDamageState>,
    crack: CrackField,
    config: PlasticDamageConfig,
    time: f64,
    velocity_time: f64,
    steps: usize,
    primed: bool,
    plastic_dissipation: f64,
    damage_dissipation: f64,
    grip_kinetic_work: f64,
    grip_override_work: f64,
    external_work: f64,
}

impl PlasticDamageBody {
    /// Assembles a combined body from the material, initial particles and run
    /// configuration.
    pub fn new(
        geometry: Grid3D,
        material: PlasticDamage,
        particles: Vec<Particle>,
        config: PlasticDamageConfig,
    ) -> Self {
        let count = particles.len();
        let crack = CrackField::new(material.fracture(), &particles, config.grips, config.axis);
        Self {
            grid: NodeGrid::new(geometry),
            material,
            particles,
            states: vec![PlasticState::virgin(); count],
            damage_states: vec![PlasticDamageState::virgin(); count],
            crack,
            config,
            time: 0.0,
            velocity_time: 0.0,
            steps: 0,
            primed: false,
            plastic_dissipation: 0.0,
            damage_dissipation: 0.0,
            grip_kinetic_work: 0.0,
            grip_override_work: 0.0,
            external_work: 0.0,
        }
    }

    /// The combined material.
    pub fn material(&self) -> &PlasticDamage {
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

    /// The per-particle plastic history.
    pub fn states(&self) -> &[PlasticState] {
        &self.states
    }

    /// The per-particle damage history.
    pub fn damage_states(&self) -> &[PlasticDamageState] {
        &self.damage_states
    }

    /// The per-particle damage `d ∈ [0, 1]`.
    pub fn damage(&self) -> Vec<f64> {
        self.damage_states
            .iter()
            .map(|state| state.damage)
            .collect()
    }

    /// The run configuration.
    pub fn config(&self) -> &PlasticDamageConfig {
        &self.config
    }

    /// Mutable run configuration, for changing the grips mid-run.
    pub fn config_mut(&mut self) -> &mut PlasticDamageConfig {
        &mut self.config
    }

    /// The time step (s).
    pub fn dt(&self) -> f64 {
        self.config.dt
    }

    /// Current simulation time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps completed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Total conserved mass (kg).
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|p| p.mass))
    }

    /// Accumulated internal dissipation `D_p + D_d` (J).
    pub fn dissipated(&self) -> f64 {
        self.plastic_dissipation + self.damage_dissipation
    }

    /// Accumulated degraded plastic work (J).
    pub fn plastic_dissipation(&self) -> f64 {
        self.plastic_dissipation
    }

    /// Accumulated energy released by damage (J).
    pub fn damage_dissipation(&self) -> f64 {
        self.damage_dissipation
    }

    /// Accumulated grip kinetic-energy work (J).
    pub fn grip_kinetic_work(&self) -> f64 {
        self.grip_kinetic_work
    }

    /// Accumulated grip override work (J).
    pub fn grip_override_work(&self) -> f64 {
        self.grip_override_work
    }

    /// Time at which the reported particle velocity and kinetic energy are
    /// evaluated (s): `time − dt/2` after a step, `time` before the first step.
    pub fn velocity_time(&self) -> f64 {
        self.velocity_time
    }

    /// Gross work done by the grips (J).
    pub fn external_work(&self) -> f64 {
        self.external_work
    }

    /// Kinetic, stored elastic, gravitational energies and dissipation (J).
    pub fn energies(&self) -> [f64; 4] {
        let mut kinetic = Kahan::new();
        let mut elastic = Kahan::new();
        let mut potential = Kahan::new();
        for ((particle, state), damage) in self
            .particles
            .iter()
            .zip(&self.states)
            .zip(&self.damage_states)
        {
            kinetic.add(particle.kinetic_energy());
            elastic.add(
                self.material
                    .stored_energy_density(state, damage.damage, &particle.deformation)
                    .unwrap_or(f64::INFINITY)
                    * particle.rest_volume,
            );
            potential.add(-particle.mass * dot(self.config.gravity, particle.position));
        }
        [
            kinetic.value(),
            elastic.value(),
            potential.value(),
            self.dissipated(),
        ]
    }

    /// Stored elastic energy `Σ (1 − d) ψ₀(F_e) V₀` (J).
    pub fn elastic_energy(&self) -> f64 {
        self.energies()[1]
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<PlasticDamageReport, PlasticityError> {
        self.prime()?;
        self.scatter()?;
        self.update_grid();
        self.gather()?;
        self.update_plastic_damage()?;
        self.time += self.config.dt;
        self.steps += 1;
        self.velocity_time = self.time - 0.5 * self.config.dt;
        Ok(self.report())
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<PlasticDamageReport, PlasticityError> {
        let mut last = self.report();
        for _ in 0..steps {
            last = self.step()?;
        }
        Ok(last)
    }

    pub(crate) fn prime(&mut self) -> Result<(), PlasticityError> {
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

    fn scatter(&mut self) -> Result<ScatterAudit, PlasticityError> {
        let audit = transfer::scatter(
            &self.particles,
            &mut self.grid,
            self.material.plastic().elastic(),
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            PlasticityError::InvertedParticle(index)
        })?;
        for node in 0..self.grid.node_count() {
            *self.grid.force_mut(node) = [0.0; 3];
        }
        for (index, ((particle, state), damage)) in self
            .particles
            .iter()
            .zip(&self.states)
            .zip(&self.damage_states)
            .enumerate()
        {
            let stress = self
                .material
                .stress(state, damage, &particle.deformation)
                .ok_or(PlasticityError::InvertedParticle(index))?;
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
        self.apply_grips();
    }

    fn apply_grips(&mut self) {
        let Some(grips) = self.config.grips else {
            return;
        };
        let (work, kinetic_work, override_work) =
            apply_grips(&mut self.grid, grips, self.config.axis);
        let mut external = Kahan::new();
        external.add(self.external_work);
        external.add(work);
        self.external_work = external.value();
        let mut kinetic_total = Kahan::new();
        kinetic_total.add(self.grip_kinetic_work);
        kinetic_total.add(kinetic_work);
        self.grip_kinetic_work = kinetic_total.value();
        let mut override_total = Kahan::new();
        override_total.add(self.grip_override_work);
        override_total.add(override_work);
        self.grip_override_work = override_total.value();
    }

    fn gather(&mut self) -> Result<(), PlasticityError> {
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
            PlasticityError::InvertedParticle(index)
        })?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|p| !p.position.iter().all(|value| value.is_finite()))
        {
            return Err(PlasticityError::NonFiniteState(index));
        }
        Ok(())
    }

    /// Return map at every point, then the damage field of the whole body
    /// under the resulting elastic strain, then both dissipations.
    fn update_plastic_damage(&mut self) -> Result<(), PlasticityError> {
        let plastic = *self.material.plastic();
        let elastic = plastic.elastic();
        let mut updates = Vec::with_capacity(self.particles.len());
        let mut drive = Vec::with_capacity(self.particles.len());
        for (index, (particle, state)) in self
            .particles
            .iter()
            .zip(self.states.iter_mut())
            .enumerate()
        {
            let inverted = PlasticityError::InvertedParticle(index);
            let update = plastic
                .return_map(state, &particle.deformation)
                .ok_or(inverted)?;
            let energy = elastic
                .energy_density(&update.elastic_deformation)
                .ok_or(inverted)?;
            let strain = equivalent_tensile_strain(elastic, &update.elastic_deformation);
            let finite = |matrix: &Mat3| matrix.rows.iter().flatten().all(|x| x.is_finite());
            if !finite(&update.stress) || !strain.is_finite() {
                return Err(PlasticityError::NonFiniteState(index));
            }
            let history = &mut self.damage_states[index];
            history.peak_strain = history.peak_strain.max(strain);
            drive.push(0.5 * elastic.youngs_modulus() * strain * strain);
            updates.push((energy, update.plastic_dissipation));
        }
        self.crack.advance(&drive);
        let mut plastic_total = Kahan::new();
        plastic_total.add(self.plastic_dissipation);
        let mut damage_total = Kahan::new();
        damage_total.add(self.damage_dissipation);
        for (index, (energy, work)) in updates.into_iter().enumerate() {
            let volume = self.particles[index].rest_volume;
            let history = &mut self.damage_states[index];
            let next = self.crack.damage(index).max(history.damage);
            plastic_total.add((1.0 - next) * work * volume);
            damage_total.add(energy * (next - history.damage) * volume);
            history.damage = next;
        }
        self.plastic_dissipation = plastic_total.value();
        self.damage_dissipation = damage_total.value();
        Ok(())
    }

    /// Snapshot of the current state without advancing time.
    pub fn report(&self) -> PlasticDamageReport {
        let [kinetic, elastic, gravitational, dissipated] = self.energies();
        let axis = self.config.axis.min(2);
        let mut axial_total = Kahan::new();
        let mut equivalent_total = Kahan::new();
        let mut volume_total = Kahan::new();
        let mut plastic_total = Kahan::new();
        let mut damage_total = Kahan::new();
        let mut max_axial: f64 = 0.0;
        let mut max_plastic: f64 = 0.0;
        let mut max_speed: f64 = 0.0;
        let mut broken = 0_usize;
        for ((particle, state), damage) in self
            .particles
            .iter()
            .zip(&self.states)
            .zip(&self.damage_states)
        {
            if let Some(stress) = self.material.stress(state, damage, &particle.deformation) {
                let deviator = deviatoric(&stress);
                let equivalent = (1.5 * deviator.frobenius_squared()).sqrt();
                axial_total.add(stress.rows[axis][axis] * particle.rest_volume);
                equivalent_total.add(equivalent * particle.rest_volume);
                max_axial = max_axial.max(stress.rows[axis][axis]);
            }
            volume_total.add(particle.rest_volume);
            plastic_total.add(state.equivalent_plastic_strain);
            max_plastic = max_plastic.max(state.equivalent_plastic_strain);
            damage_total.add(damage.damage);
            if damage.damage >= BROKEN {
                broken += 1;
            }
            max_speed = max_speed.max(norm(particle.velocity));
        }
        let volume = volume_total.value().max(f64::MIN_POSITIVE);
        PlasticDamageReport {
            step: self.steps,
            time: self.time,
            velocity_time: self.velocity_time,
            mean_axial_stress: axial_total.value() / volume,
            max_axial_stress: max_axial,
            mean_equivalent_stress: equivalent_total.value() / volume,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            gravitational_energy: gravitational,
            dissipated,
            plastic_dissipation: self.plastic_dissipation,
            damage_dissipation: self.damage_dissipation,
            grip_kinetic_work: self.grip_kinetic_work,
            grip_override_work: self.grip_override_work,
            external_work: self.external_work,
            mean_plastic_strain: plastic_total.value() / self.particles.len().max(1) as f64,
            max_plastic_strain: max_plastic,
            mean_damage: damage_total.value() / self.particles.len().max(1) as f64,
            broken_fraction: broken as f64 / self.particles.len().max(1) as f64,
            max_speed,
            mass: self.mass(),
        }
    }
}

/// Deviatoric part of a symmetric 3×3 matrix.
fn deviatoric(matrix: &Mat3) -> Mat3 {
    let mean = matrix.trace() / 3.0;
    *matrix - Mat3::IDENTITY.scale(mean)
}
