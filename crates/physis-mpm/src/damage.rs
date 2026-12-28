//! Scalar damage and fracture-energy accounting for MPM.
//!
//! Blueprint §6.2 asks the discretisation to carry *fracture* as well as
//! large-deformation elasticity. The elastic core in [`crate::solver`] is
//! deliberately left untouched: it integrates an undamaged neo-Hookean body.
//! This module adds the extra history a tearing material needs — a per-particle
//! scalar damage `d ∈ [0, 1]` — and a solver that couples it back into the
//! momentum balance through a degraded stiffness.
//!
//! ## Constitutive model
//!
//! Stiffness degrades isotropically by `(1 − d)`:
//!
//! ```text
//! ψ(F, d) = (1 − d) ψ₀(F)        τ(F, d) = (1 − d) τ₀(F)
//! ```
//!
//! with `ψ₀`, `τ₀` the undamaged [`NeoHookean`] energy and Kirchhoff stress. The
//! damage is driven by the **tensile equivalent strain**
//!
//! ```text
//! ε_eq = max(0, λ_max(F) − 1)
//! ```
//!
//! where `λ_max` is the largest principal stretch of `F` (the square root of the
//! largest eigenvalue of `FᵀF`). Compression therefore does no damage, and rigid
//! rotation does none either because only the stretch enters.
//!
//! ## Damage law and fracture energy
//!
//! A local scalar damage model needs a softening law and a length scale to make
//! the dissipated energy a *material* property. We use a crack-band model of
//! width `ℓ_c` ([`FractureParams::band_width`]): the damage is a function of the
//! irreversibly increasing maximum strain `κ = max ε_eq`,
//!
//! ```text
//! d(κ) = 0                                              κ ≤ ε₀
//! d(κ) = (E κ − f_t (ε_f − κ)/(ε_f − ε₀)) / (E κ)        ε₀ < κ < ε_f
//! d(κ) = 1                                              κ ≥ ε_f
//! ```
//!
//! which makes the uniaxial stress
//! `σ(κ) = (1 − d) E κ = f_t (ε_f − κ)/(ε_f − ε₀)` rise linearly to the tensile
//! strength `f_t` at `ε₀ = f_t / E` and then fall linearly to zero at
//!
//! ```text
//! ε_f = ε₀ + 2 G_c / (f_t ℓ_c).
//! ```
//!
//! The softening work per unit volume is then `½ f_t (ε_f − ε₀) = G_c / ℓ_c`, so
//! a fully failed band of volume `A ℓ_c` dissipates exactly `G_c A`. That is the
//! `∫ G_c dA` the module reports against.
//!
//! ## Energy bookkeeping
//!
//! With `ψ = (1 − d) ψ₀`, the mechanical energy balance is
//!
//! ```text
//! d/dt (K + ψ) = stress power − ψ₀ ḋ,
//! ```
//!
//! so `ψ₀ ḋ` is the rate energy leaves the mechanical system through damage.
//! [`FractureBody`] accumulates that as [`DamageReport::dissipated`]; it is the
//! energy actually released by the model, and it should approach `G_c A`.
//! [`DamageReport::released`] is the drop of stored elastic energy from its peak
//! (the elastic energy made available by damage). A physical model can never
//! release more elastic energy than the fracture energy consumes plus what is
//! still stored, which the tests assert.

use std::fmt;

use physis_discir::Grid3D;

use crate::grid::{NodeGrid, Walls};
use crate::mat3::{Mat3, dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit, TransferScheme};

/// Errors from the fracture solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FractureError {
    /// The fracture parameters are not physically admissible.
    InvalidParameters,
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's state is no longer finite.
    NonFiniteState(usize),
}

impl fmt::Display for FractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FractureError::InvalidParameters => {
                f.write_str("fracture parameters must be positive and finite")
            }
            FractureError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            FractureError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for FractureError {}

/// Material point of a damage model: tensile strength, fracture energy and the
/// crack-band length that turns `G_c` into a per-volume softening law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureParams {
    /// Tensile strength `f_t` (Pa).
    tensile_strength: f64,
    /// Fracture energy `G_c` (J/m²): energy to create a unit of crack area.
    fracture_energy: f64,
    /// Crack-band width `ℓ_c` (m); the localisation length the energy is
    /// smeared over. Normally one particle spacing.
    band_width: f64,
    /// Young's modulus `E` (Pa) that sets the damage-onset strain `f_t / E`.
    youngs: f64,
}

impl FractureParams {
    /// Builds a fracture model, rejecting non-positive or non-finite inputs.
    pub fn new(
        tensile_strength: f64,
        fracture_energy: f64,
        band_width: f64,
        youngs: f64,
    ) -> Result<Self, FractureError> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(tensile_strength)
            || !positive(fracture_energy)
            || !positive(band_width)
            || !positive(youngs)
        {
            return Err(FractureError::InvalidParameters);
        }
        Ok(Self {
            tensile_strength,
            fracture_energy,
            band_width,
            youngs,
        })
    }

    /// Tensile strength `f_t` (Pa).
    pub fn tensile_strength(&self) -> f64 {
        self.tensile_strength
    }

    /// Fracture energy `G_c` (J/m²).
    pub fn fracture_energy(&self) -> f64 {
        self.fracture_energy
    }

    /// Crack-band width `ℓ_c` (m).
    pub fn band_width(&self) -> f64 {
        self.band_width
    }

    /// Young's modulus `E` (Pa).
    pub fn youngs(&self) -> f64 {
        self.youngs
    }

    /// Strain at which damage starts, `ε₀ = f_t / E`.
    pub fn onset_strain(&self) -> f64 {
        self.tensile_strength / self.youngs
    }

    /// Strain at which damage reaches one, `ε_f = ε₀ + 2 G_c / (f_t ℓ_c)`.
    pub fn failure_strain(&self) -> f64 {
        self.onset_strain() + 2.0 * self.fracture_energy / (self.tensile_strength * self.band_width)
    }

    /// Damage `d(κ)` for an irreversible maximum tensile strain `κ`.
    ///
    /// Monotone non-decreasing in `κ` and clamped to `[0, 1]`, so a history that
    /// only ever raises `κ` can only ever raise `d`: there is no healing.
    pub fn damage(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= onset {
            return 0.0;
        }
        if strain >= failure {
            return 1.0;
        }
        let stress = self.tensile_strength * (failure - strain) / (failure - onset);
        let undamaged = self.youngs * strain;
        (1.0 - stress / undamaged).clamp(0.0, 1.0)
    }

    /// Uniaxial equivalent stress `σ(κ)` the damage law implies.
    pub fn equivalent_stress(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= 0.0 {
            return 0.0;
        }
        if strain <= onset {
            self.youngs * strain
        } else if strain >= failure {
            0.0
        } else {
            self.tensile_strength * (failure - strain) / (failure - onset)
        }
    }

    /// Softening work per unit reference volume at maximum strain `κ`.
    ///
    /// For `κ ≥ ε_f` this is `½ f_t (ε_f − ε₀) = G_c / ℓ_c`, so a failed band of
    /// volume `A ℓ_c` carries `G_c A` of fracture energy.
    pub fn softening_work_density(&self, strain: f64) -> f64 {
        let onset = self.onset_strain();
        let failure = self.failure_strain();
        if !strain.is_finite() || strain <= onset {
            return 0.0;
        }
        let clamped = strain.min(failure);
        // ∫_{ε₀}^{κ} f_t (ε_f − s)/(ε_f − ε₀) ds
        let triangle = 0.5 * (clamped - onset) / (failure - onset)
            * self.tensile_strength
            * (2.0 * failure - onset - clamped);
        triangle.max(0.0)
    }
}

/// Largest principal stretch of a deformation gradient.
pub fn max_principal_stretch(deformation: &Mat3) -> f64 {
    let c = deformation.transpose() * *deformation;
    let lambda_sq = largest_eigenvalue_symmetric(c.rows);
    lambda_sq.max(0.0).sqrt()
}

/// Tensile equivalent strain `max(0, λ_max − 1)`.
pub fn equivalent_tensile_strain(deformation: &Mat3) -> f64 {
    (max_principal_stretch(deformation) - 1.0).max(0.0)
}

/// Largest eigenvalue of a symmetric 3×3 matrix, by cyclic Jacobi rotations.
// The rotation writes two rows and two columns by index, which an iterator
// cannot express without aliasing.
#[allow(clippy::needless_range_loop)]
fn largest_eigenvalue_symmetric(mut a: [[f64; 3]; 3]) -> f64 {
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    for _ in 0..32 {
        let mut best = (0, 1);
        let mut largest = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > largest {
                largest = a[i][j].abs();
                best = (i, j);
            }
        }
        let (p, q) = best;
        if a[p][q].abs() <= 1e-15 * scale {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        let apq = a[p][q];
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k][p] = new_kp;
                a[p][k] = new_kp;
                a[k][q] = new_kq;
                a[q][k] = new_kq;
            }
        }
    }
    a[0][0].max(a[1][1]).max(a[2][2])
}

/// Loading grips: prescribe the axial velocity on the two end layers.
///
/// The bounds are read along the loading axis of the solver configuration
/// (`FractureConfig::axis` / `PlasticConfig::axis`): `x` by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grips {
    /// Nodes at or below this coordinate along the loading axis form the left
    /// grip.
    pub low_x: f64,
    /// Nodes at or above this coordinate along the loading axis form the right
    /// grip.
    pub high_x: f64,
    /// Prescribed axial velocity of the left grip (m/s), normally negative.
    pub left_velocity: f64,
    /// Prescribed axial velocity of the right grip (m/s), normally positive.
    pub right_velocity: f64,
}

/// Run configuration for the damaging solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureConfig {
    /// Time step (s).
    pub dt: f64,
    /// Gravity vector (m/s²).
    pub gravity: [f64; 3],
    /// Transfer scheme.
    pub scheme: TransferScheme,
    /// Wall treatment on the six faces.
    pub walls: Walls,
    /// Optional displacement-controlled grips.
    pub grips: Option<Grips>,
    /// Loading and axial-reporting axis: `0` = x, `1` = y, `2` = z.
    ///
    /// Grips and the axial stress fields of the report are aligned with this
    /// axis. It defaults to `0` so an x-bar is unchanged.
    pub axis: usize,
}

impl FractureConfig {
    /// A configuration with the given step and no gravity, walls or grips.
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            gravity: [0.0; 3],
            scheme: TransferScheme::Apic,
            walls: Walls::open(),
            grips: None,
            axis: 0,
        }
    }
}

/// Per-step audit of the damage run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamageReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Mean axial (Kirchhoff) stress over the body along the loading axis,
    /// `Σ (1−d) τ_aa V₀ / Σ V₀` (Pa).
    pub mean_axial_stress: f64,
    /// Largest axial Kirchhoff stress along the loading axis (Pa).
    pub max_axial_stress: f64,
    /// Kinetic energy `Σ ½ m |v|²` (J).
    pub kinetic_energy: f64,
    /// Stored elastic energy `Σ (1−d) ψ₀ V₀` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Accumulated dissipated energy `Σ ∫ ψ₀ ḋ V₀` (J).
    pub dissipated: f64,
    /// Elastic energy released from its peak, `max Ψ_stored − Ψ_stored` (J).
    pub released: f64,
    /// Compensated total mass (kg).
    pub mass: f64,
    /// Largest particle speed (m/s).
    pub max_speed: f64,
    /// Mean damage over the body.
    pub mean_damage: f64,
    /// Fraction of particles with `d ≥ 1 − 1e-9`.
    pub broken_fraction: f64,
    /// Net external work done by the grips (J).
    pub external_work: f64,
}

/// A damaging MPM body: neo-Hookean elasticity with per-particle scalar damage.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureBody {
    grid: NodeGrid,
    material: NeoHookean,
    particles: Vec<Particle>,
    params: FractureParams,
    config: FractureConfig,
    damage: Vec<f64>,
    peak_strain: Vec<f64>,
    initial_positions: Vec<[f64; 3]>,
    time: f64,
    steps: usize,
    primed: bool,
    dissipated: f64,
    peak_stored: f64,
    external_work: f64,
}

impl FractureBody {
    /// Assembles a damaging body from the elastic material and initial particles.
    pub fn new(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        params: FractureParams,
        config: FractureConfig,
    ) -> Self {
        let count = particles.len();
        let initial_positions = particles.iter().map(|p| p.position).collect();
        Self {
            grid: NodeGrid::new(geometry),
            material,
            particles,
            params,
            config,
            damage: vec![0.0; count],
            peak_strain: vec![0.0; count],
            initial_positions,
            time: 0.0,
            steps: 0,
            primed: false,
            dissipated: 0.0,
            peak_stored: 0.0,
            external_work: 0.0,
        }
    }

    /// The material.
    pub fn material(&self) -> &NeoHookean {
        &self.material
    }

    /// The fracture parameters.
    pub fn params(&self) -> &FractureParams {
        &self.params
    }

    /// The particles.
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Mutable particle access, for initial conditions.
    pub fn particles_mut(&mut self) -> &mut [Particle] {
        &mut self.particles
    }

    /// The per-particle damage, `d ∈ [0, 1]`.
    pub fn damage(&self) -> &[f64] {
        &self.damage
    }

    /// The run configuration.
    pub fn config(&self) -> &FractureConfig {
        &self.config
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

    /// Energies `[kinetic, stored elastic, gravitational, dissipated]` (J).
    pub fn energies(&self) -> [f64; 4] {
        let mut kinetic = Kahan::new();
        let mut elastic = Kahan::new();
        let mut potential = Kahan::new();
        for (particle, damage) in self.particles.iter().zip(&self.damage) {
            kinetic.add(particle.kinetic_energy());
            elastic.add(
                self.stored_energy_density(&particle.deformation, *damage) * particle.rest_volume,
            );
            potential.add(-particle.mass * dot(self.config.gravity, particle.position));
        }
        [
            kinetic.value(),
            elastic.value(),
            potential.value(),
            self.dissipated,
        ]
    }

    fn stored_energy_density(&self, deformation: &Mat3, damage: f64) -> f64 {
        (1.0 - damage)
            * self
                .material
                .energy_density(deformation)
                .unwrap_or(f64::INFINITY)
    }

    /// Stored elastic energy `Σ (1−d) ψ₀ V₀` (J).
    pub fn elastic_energy(&self) -> f64 {
        self.energies()[1]
    }

    /// Accumulated dissipated energy (J).
    pub fn dissipated(&self) -> f64 {
        self.dissipated
    }

    /// Elastic energy released from its peak (J).
    pub fn released(&self) -> f64 {
        (self.peak_stored - self.elastic_energy()).max(0.0)
    }

    /// Net work done by the grips (J).
    pub fn external_work(&self) -> f64 {
        self.external_work
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<DamageReport, FractureError> {
        self.prime()?;
        self.scatter()?;
        self.update_grid();
        self.gather()?;
        self.update_damage()?;
        self.time += self.config.dt;
        self.steps += 1;
        let stored = self.elastic_energy();
        self.peak_stored = self.peak_stored.max(stored);
        Ok(self.report())
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<DamageReport, FractureError> {
        let mut last = self.report();
        for _ in 0..steps {
            last = self.step()?;
        }
        Ok(last)
    }

    pub(crate) fn prime(&mut self) -> Result<(), FractureError> {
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

    /// Reuses the exact mass/momentum scatter, then overwrites the force with
    /// the damage-degraded Kirchhoff stress `(1−d) τ₀`.
    fn scatter(&mut self) -> Result<ScatterAudit, FractureError> {
        let audit = transfer::scatter(
            &self.particles,
            &mut self.grid,
            &self.material,
            self.config.scheme,
        )
        .ok_or_else(|| {
            let index = self
                .particles
                .iter()
                .position(|particle| !particle.is_invertible())
                .unwrap_or(0);
            FractureError::InvertedParticle(index)
        })?;
        for node in 0..self.grid.node_count() {
            *self.grid.force_mut(node) = [0.0; 3];
        }
        for (index, (particle, damage)) in self.particles.iter().zip(&self.damage).enumerate() {
            let weight = (1.0 - damage).max(0.0);
            if weight == 0.0 {
                continue;
            }
            let undamaged = self
                .material
                .kirchhoff_stress(&particle.deformation)
                .ok_or(FractureError::InvertedParticle(index))?;
            let stress = undamaged.scale(weight);
            let stencil = transfer::stencil(&self.grid, particle.position);
            for slot in 0..crate::transfer::STENCIL {
                let traction = stress.mul_vec(stencil.gradients[slot]);
                let force = self.grid.force_mut(stencil.nodes[slot]);
                for (component, value) in force.iter_mut().zip(traction) {
                    *component -= particle.rest_volume * value;
                }
            }
        }
        Ok(audit)
    }

    fn update_damage(&mut self) -> Result<(), FractureError> {
        let mut dissipated = Kahan::new();
        dissipated.add(self.dissipated);
        for (index, particle) in self.particles.iter().enumerate() {
            let strain = equivalent_tensile_strain(&particle.deformation);
            if !strain.is_finite() {
                return Err(FractureError::NonFiniteState(index));
            }
            let peak = self.peak_strain[index].max(strain);
            self.peak_strain[index] = peak;
            let previous = self.damage[index];
            let next = self.params.damage(peak).max(previous);
            let undamaged = self.material.energy_density(&particle.deformation);
            if let Some(energy) = undamaged {
                let increment = energy * (next - previous) * particle.rest_volume;
                dissipated.add(increment);
            }
            self.damage[index] = next;
        }
        self.dissipated = dissipated.value();
        Ok(())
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
        let axis = self.config.axis.min(2);
        let mut work = Kahan::new();
        for node in 0..self.grid.node_count() {
            let position = self.grid.position(node);
            let target = if position[axis] <= grips.low_x {
                Some(grips.left_velocity)
            } else if position[axis] >= grips.high_x {
                Some(grips.right_velocity)
            } else {
                None
            };
            let Some(target) = target else {
                continue;
            };
            // The constraint replaces the natural velocity `v_nat` with
            // `target` using impulse `J = m (target − v_nat)`; this records
            // the impulse work `J · target = m (target − v_nat) target` at the
            // constrained velocity (differing from the kinetic-energy change
            // `½ m (target² − v_nat²)` by the override dissipation
            // `½ m (target − v_nat)²`).
            let natural = self.grid.velocity(node)[axis];
            let mass = self.grid.mass(node);
            work.add(mass * (target - natural) * target);
            self.grid.velocity_mut(node)[axis] = target;
        }
        self.external_work += work.value();
    }

    fn gather(&mut self) -> Result<(), FractureError> {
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
            FractureError::InvertedParticle(index)
        })?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|p| !p.position.iter().all(|value| value.is_finite()))
        {
            return Err(FractureError::NonFiniteState(index));
        }
        Ok(())
    }

    /// Snapshot of the current damage state without advancing time.
    pub fn report(&self) -> DamageReport {
        let [kinetic, elastic, gravitational, dissipated] = self.energies();
        let axis = self.config.axis.min(2);
        let mut axial_total = Kahan::new();
        let mut volume_total = Kahan::new();
        let mut max_axial: f64 = 0.0;
        let mut max_speed: f64 = 0.0;
        let mut damage_total = Kahan::new();
        let mut broken = 0_usize;
        for (particle, damage) in self.particles.iter().zip(&self.damage) {
            if let Some(stress) = self.material.kirchhoff_stress(&particle.deformation) {
                let axial = (1.0 - damage) * stress.rows[axis][axis];
                axial_total.add(axial * particle.rest_volume);
                max_axial = max_axial.max(axial);
            }
            volume_total.add(particle.rest_volume);
            max_speed = max_speed.max(norm(particle.velocity));
            damage_total.add(*damage);
            if *damage >= 1.0 - 1e-9 {
                broken += 1;
            }
        }
        let volume = volume_total.value().max(f64::MIN_POSITIVE);
        DamageReport {
            step: self.steps,
            time: self.time,
            mean_axial_stress: axial_total.value() / volume,
            max_axial_stress: max_axial,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            gravitational_energy: gravitational,
            dissipated,
            released: self.released(),
            mass: self.mass(),
            max_speed,
            mean_damage: damage_total.value() / self.particles.len().max(1) as f64,
            broken_fraction: broken as f64 / self.particles.len().max(1) as f64,
            external_work: self.external_work,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FractureError, FractureParams, equivalent_tensile_strain, max_principal_stretch};
    use crate::mat3::Mat3;

    fn params() -> FractureParams {
        // E = 10 kPa, f_t = 200 Pa, G_c = 1.6 J/m², l_c = 0.05 m.
        FractureParams::new(200.0, 1.6, 0.05, 1.0e4).unwrap()
    }

    #[test]
    fn onset_and_failure_strains_follow_the_law() {
        let params = params();
        assert!((params.onset_strain() - 0.02).abs() < 1e-12);
        // ε_f = ε₀ + 2 G_c / (f_t l_c) = 0.02 + 2*1.6/(200*0.05) = 0.34.
        assert!((params.failure_strain() - 0.34).abs() < 1e-12);
    }

    #[test]
    fn stress_rises_to_the_tensile_strength_then_softens() {
        let params = params();
        assert!((params.equivalent_stress(params.onset_strain()) - 200.0).abs() < 1e-9);
        assert_eq!(params.equivalent_stress(params.failure_strain()), 0.0);
        let midpoint = 0.5 * (params.onset_strain() + params.failure_strain());
        assert!((params.equivalent_stress(midpoint) - 100.0).abs() < 1e-9);
    }

    #[test]
    fn softening_work_at_failure_is_the_crack_band_density() {
        let params = params();
        let expected = params.fracture_energy() / params.band_width();
        let work = params.softening_work_density(params.failure_strain());
        assert!((work - expected).abs() < 1e-9, "{work} vs {expected}");
        assert_eq!(params.softening_work_density(params.onset_strain()), 0.0);
    }

    #[test]
    fn damage_is_monotone_and_never_heals() {
        let params = params();
        let mut previous = 0.0;
        for i in 0..=10_000 {
            let strain = i as f64 * 1.0e-4;
            let damage = params.damage(strain);
            assert!(damage >= previous, "damage fell at strain {strain}");
            assert!((0.0..=1.0).contains(&damage));
            previous = damage;
        }
    }

    #[test]
    fn rotation_does_not_drive_damage() {
        let angle: f64 = 0.9;
        let rotation = Mat3::from_rows([
            [angle.cos(), -angle.sin(), 0.0],
            [angle.sin(), angle.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert!((max_principal_stretch(&rotation) - 1.0).abs() < 1e-12);
        assert_eq!(equivalent_tensile_strain(&rotation), 0.0);
    }

    #[test]
    fn compression_does_not_drive_damage() {
        let compression = Mat3::diag([0.9, 0.95, 0.95]);
        assert_eq!(equivalent_tensile_strain(&compression), 0.0);
        let tension = Mat3::diag([1.3, 0.9, 0.9]);
        assert!((equivalent_tensile_strain(&tension) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(
            FractureParams::new(0.0, 1.0, 0.1, 1.0),
            Err(FractureError::InvalidParameters)
        );
        assert_eq!(
            FractureParams::new(1.0, -1.0, 0.1, 1.0),
            Err(FractureError::InvalidParameters)
        );
        assert_eq!(
            FractureParams::new(1.0, 1.0, f64::NAN, 1.0),
            Err(FractureError::InvalidParameters)
        );
    }

    #[test]
    fn scatter_reports_actual_inverted_particle_index() {
        let grid = physis_discir::Grid3D::cube(1.0, 4).unwrap();
        let material = crate::NeoHookean::from_youngs(1.0e4, 0.3, 1000.0).unwrap();
        let params = FractureParams::new(1.0e3, 1.0, 0.1, 1.0).unwrap();
        let p0 = crate::Particle::at_rest([0.4, 0.4, 0.4], 10.0, 0.01);
        let mut p1 = crate::Particle::at_rest([0.6, 0.6, 0.6], 10.0, 0.01);
        p1.deformation = Mat3::diag([-1.0, 1.0, 1.0]);
        let mut body = super::FractureBody::new(
            grid,
            material,
            vec![p0, p1],
            params,
            super::FractureConfig::new(1.0e-3),
        );
        assert_eq!(
            body.scatter().err(),
            Some(FractureError::InvertedParticle(1))
        );
    }
}
