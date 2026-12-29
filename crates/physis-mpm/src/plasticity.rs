//! J2 (von Mises) plasticity with a small isotropic hardening for MPM.
//!
//! Blueprint §6.2 asks MPM for large-deformation soft tissue and fracture, and
//! soft tissue yields. The elastic core in [`crate::solver`] is left untouched;
//! this module adds an opt-in rate-independent **J2 (von Mises) return
//! mapping** carried by each particle, with a multiplicative split
//!
//! ```text
//! F = F_e F_p
//! ```
//!
//! so that the elastic deformation `F_e` continues to feed the existing
//! [`NeoHookean`] stress and strain-energy law unchanged. The plastic part
//! `F_p` is a pure rotation-and-stretch history variable; the solver never sees
//! it except through the stress.
//!
//! ## Return mapping
//!
//! At each particle the trial elastic distortion is `F_e^tr = F (F_p^n)⁻¹`,
//! with Kirchhoff stress `τ^tr = τ(F_e^tr)`. The deviator
//! `s = dev τ` has von Mises equivalent `q = sqrt(3/2 s:s)` and yields when
//!
//! ```text
//! q > σ_y + H α
//! ```
//!
//! where `σ_y` is the initial yield stress and `H` a small linear hardening
//! modulus. An associative radial return gives the plastic multiplier
//!
//! ```text
//! Δγ = (q − σ_y − H α) / (3μ + H)
//! ```
//!
//! and updates the plastic flow `L_p = Δγ (3/2) s/q` with the exponential map,
//! `F_p ← exp(L_p) F_p`, so the plastic deformation is exactly incompressible
//! and invariant under rigid rotation. The return is iterated to convergence
//! against the finite-strain neo-Hookean stress, so the final equivalent stress
//! lies on the yield surface `σ_y + H α` to tolerance rather than only to first
//! order in the strain.
//!
//! ## Energy bookkeeping
//!
//! The stored elastic energy is `ψ(F_e)` from the same neo-Hookean law, and the
//! plastic work is accumulated from the hardening curve,
//!
//! ```text
//! D_p = ∫ (σ_y + H α) dα,
//! ```
//!
//! which is non-negative because both `σ_y` and `H` are non-negative. The
//! mechanical balance is therefore
//!
//! ```text
//! K + ψ(F_e) + D_p + V_g = initial + W_ext,
//! ```
//!
//! up to the transfer and time-integration error the elastic core already has.
//! [`PlasticBody`] reports every term so the tests can assert that the ledger
//! never creates energy.

use std::fmt;

use physis_discir::Grid3D;

use crate::damage::{Grips, apply_grips};
use crate::grid::{NodeGrid, Walls};
use crate::mat3::{Mat3, dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit, TransferScheme};

/// Largest number of return-mapping corrections per particle per step.
const MAX_RETURN_ITERATIONS: usize = 16;

/// Relative tolerance on the yield surface, applied to the current yield stress.
const YIELD_TOLERANCE: f64 = 1.0e-10;

/// Errors from building or stepping a plastic body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlasticityError {
    /// The yield stress must be positive and finite.
    NonPositiveYieldStress,
    /// The hardening modulus must be non-negative and finite.
    InvalidHardening,
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's state is no longer finite.
    NonFiniteState(usize),
}

impl fmt::Display for PlasticityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlasticityError::NonPositiveYieldStress => {
                f.write_str("yield stress must be positive and finite")
            }
            PlasticityError::InvalidHardening => {
                f.write_str("hardening modulus must be non-negative and finite")
            }
            PlasticityError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            PlasticityError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for PlasticityError {}

/// A J2 elastoplastic neo-Hookean solid with linear isotropic hardening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct J2Plasticity {
    elastic: NeoHookean,
    yield_stress: f64,
    hardening: f64,
}

impl J2Plasticity {
    /// Builds a plastic material from the elastic law, the initial yield
    /// stress `σ_y` (Pa) and the isotropic hardening modulus `H` (Pa).
    ///
    /// `H = 0` is perfect plasticity; a small positive value gives the gently
    /// rising stress plateau of a hardening metal or tissue.
    pub fn new(
        elastic: NeoHookean,
        yield_stress: f64,
        hardening: f64,
    ) -> Result<Self, PlasticityError> {
        if !(yield_stress.is_finite() && yield_stress > 0.0) {
            return Err(PlasticityError::NonPositiveYieldStress);
        }
        if !(hardening.is_finite() && hardening >= 0.0) {
            return Err(PlasticityError::InvalidHardening);
        }
        Ok(Self {
            elastic,
            yield_stress,
            hardening,
        })
    }

    /// Builds a plastic material from Young's modulus, Poisson ratio and
    /// density.
    pub fn from_youngs(
        youngs: f64,
        poisson: f64,
        density: f64,
        yield_stress: f64,
        hardening: f64,
    ) -> Result<Self, PlasticityError> {
        let elastic = NeoHookean::from_youngs(youngs, poisson, density)
            .map_err(|_| PlasticityError::NonPositiveYieldStress)?;
        Self::new(elastic, yield_stress, hardening)
    }

    /// The underlying elastic law, evaluated on `F_e`.
    pub fn elastic(&self) -> &NeoHookean {
        &self.elastic
    }

    /// Initial yield stress `σ_y` (Pa, Kirchhoff).
    pub fn yield_stress(&self) -> f64 {
        self.yield_stress
    }

    /// Isotropic hardening modulus `H` (Pa).
    pub fn hardening(&self) -> f64 {
        self.hardening
    }

    /// Current yield stress `σ_y + H α` for accumulated plastic strain `α`.
    pub fn current_yield_stress(&self, state: &PlasticState) -> f64 {
        self.yield_stress + self.hardening * state.equivalent_plastic_strain
    }

    /// Kirchhoff stress at the current state, without advancing it.
    pub fn stress(&self, state: &PlasticState, deformation: &Mat3) -> Option<Mat3> {
        let elastic = elastic_distortion(deformation, &state.plastic_deformation)?;
        self.elastic.kirchhoff_stress(&elastic)
    }

    /// Stored elastic energy density `ψ(F_e)` (J/m³).
    pub fn stored_energy_density(&self, state: &PlasticState, deformation: &Mat3) -> Option<f64> {
        let elastic = elastic_distortion(deformation, &state.plastic_deformation)?;
        self.elastic.energy_density(&elastic)
    }

    /// Runs the J2 return mapping for total deformation `deformation` and
    /// commits the new plastic history to `state`.
    ///
    /// This is [`Self::return_map_scaled`] with an undamaged yield surface.
    pub fn return_map(
        &self,
        state: &mut PlasticState,
        deformation: &Mat3,
    ) -> Option<PlasticUpdate> {
        self.return_map_scaled(state, deformation, 1.0)
    }

    /// Runs the J2 return mapping against a yield surface scaled by
    /// `yield_scale`, `σ_y + H α → yield_scale (σ_y + H α)`.
    ///
    /// A combined plastic-damage model passes its current degradation
    /// `1 − d`, so damage softens the yield surface (Lemaitre coupling). The
    /// returned stress is the effective stress `τ₀ = τ(F_e)` on the scaled
    /// surface and `plastic_dissipation` is the effective plastic work
    /// `∫ yield_scale (σ_y + H α) dα`; the caller applies the degradation to
    /// both the stress and the dissipation ledger. A scale of one reproduces
    /// the undamaged [`Self::return_map`].
    pub fn return_map_scaled(
        &self,
        state: &mut PlasticState,
        deformation: &Mat3,
        yield_scale: f64,
    ) -> Option<PlasticUpdate> {
        if !(yield_scale.is_finite() && yield_scale >= 0.0) {
            return None;
        }
        let jacobian = deformation.determinant();
        if !jacobian.is_finite() || jacobian <= 0.0 {
            return None;
        }
        let start_alpha = state.equivalent_plastic_strain;
        let trial_left = elastic_left_cauchy(deformation, &state.plastic_deformation)?;
        let trial_elastic = symmetric_sqrt(&trial_left)?;
        let trial_stress = self.elastic.kirchhoff_stress(&trial_elastic)?;
        let trial_deviator = deviatoric(&trial_stress);
        let trial_equivalent = (1.5 * trial_deviator.frobenius_squared()).sqrt();
        let trial_yield = yield_scale * (self.yield_stress + self.hardening * start_alpha);
        if trial_equivalent <= trial_yield * (1.0 + YIELD_TOLERANCE) {
            return Some(PlasticUpdate {
                stress: trial_stress,
                elastic_deformation: trial_elastic,
                yielded: false,
                delta_alpha: 0.0,
                plastic_dissipation: 0.0,
            });
        }
        let direction = trial_deviator.scale(1.5 / trial_equivalent);
        let tangent = 3.0 * self.elastic.mu() + yield_scale * self.hardening;
        if !tangent.is_finite() || tangent <= 0.0 {
            return None;
        }
        let mut delta_gamma = (trial_equivalent - trial_yield) / tangent;
        if !delta_gamma.is_finite() || delta_gamma < 0.0 {
            return None;
        }
        let mut low = 0.0_f64;
        let mut high: Option<f64> = None;
        let mut elastic = trial_elastic;
        let mut stress = trial_stress;
        let mut converged = false;
        let max_iterations = MAX_RETURN_ITERATIONS.max(64);
        for _ in 0..max_iterations {
            let relaxation = matrix_exp(direction.scale(-2.0 * delta_gamma));
            let product = relaxation * trial_left;
            let left = (product + product.transpose()).scale(0.5);
            elastic = symmetric_sqrt(&left)?;
            stress = self.elastic.kirchhoff_stress(&elastic)?;
            let deviator = deviatoric(&stress);
            let equivalent = (1.5 * deviator.frobenius_squared()).sqrt();
            let yield_stress =
                yield_scale * (self.yield_stress + self.hardening * (start_alpha + delta_gamma));
            let residual = equivalent - yield_stress;
            if !residual.is_finite() || !yield_stress.is_finite() {
                return None;
            }
            if residual.abs() <= YIELD_TOLERANCE * yield_stress.max(1.0) {
                converged = true;
                break;
            }
            if residual > 0.0 {
                low = low.max(delta_gamma);
            } else {
                high = Some(high.map_or(delta_gamma, |h| h.min(delta_gamma)));
            }
            let candidate = delta_gamma + residual / tangent;
            delta_gamma = match high {
                Some(hi) if !candidate.is_finite() || candidate <= low || candidate >= hi => {
                    0.5 * (low + hi)
                }
                Some(_) => candidate,
                None if candidate.is_finite() && candidate > low => candidate,
                None => return None,
            };
        }
        if !converged || !delta_gamma.is_finite() {
            return None;
        }
        let plastic = elastic.inverse()? * *deformation;
        let plastic_dissipation = yield_scale
            * (self.yield_stress
                + 0.5 * self.hardening * (start_alpha + start_alpha + delta_gamma))
            * delta_gamma;
        state.plastic_deformation = plastic;
        state.equivalent_plastic_strain = start_alpha + delta_gamma;
        Some(PlasticUpdate {
            stress,
            elastic_deformation: elastic,
            yielded: true,
            delta_alpha: delta_gamma,
            plastic_dissipation,
        })
    }
}

/// Per-particle plastic history: the plastic deformation gradient `F_p` and the
/// accumulated equivalent plastic strain `α`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticState {
    /// Plastic part `F_p` of the multiplicative split `F = F_e F_p`.
    pub plastic_deformation: Mat3,
    /// Accumulated equivalent plastic strain `α = ∫ dγ`.
    pub equivalent_plastic_strain: f64,
}

impl PlasticState {
    /// A virgin state: `F_p = I`, `α = 0`.
    pub fn virgin() -> Self {
        Self {
            plastic_deformation: Mat3::IDENTITY,
            equivalent_plastic_strain: 0.0,
        }
    }
}

impl Default for PlasticState {
    fn default() -> Self {
        Self::virgin()
    }
}

/// What one return mapping produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticUpdate {
    /// Kirchhoff stress after the return (Pa).
    pub stress: Mat3,
    /// Elastic distortion `F_e = F F_p⁻¹`.
    pub elastic_deformation: Mat3,
    /// Whether any plastic flow occurred.
    pub yielded: bool,
    /// Equivalent plastic strain increment `Δα`.
    pub delta_alpha: f64,
    /// Plastic work dissipated per unit reference volume (J/m³).
    pub plastic_dissipation: f64,
}

/// Deviatoric part of a symmetric 3×3 matrix.
fn deviatoric(matrix: &Mat3) -> Mat3 {
    let mean = matrix.trace() / 3.0;
    *matrix - Mat3::IDENTITY.scale(mean)
}

/// Symmetric elastic distortion `F_e = sqrt(b_e)` from the plastic history.
fn elastic_distortion(deformation: &Mat3, plastic: &Mat3) -> Option<Mat3> {
    symmetric_sqrt(&elastic_left_cauchy(deformation, plastic)?)
}

/// Elastic left Cauchy–Green trial `b_e = F C_p⁻¹ Fᵀ`, where `C_p = F_pᵀ F_p`.
fn elastic_left_cauchy(deformation: &Mat3, plastic: &Mat3) -> Option<Mat3> {
    let plastic_cauchy = plastic.transpose() * *plastic;
    let inverse = plastic_cauchy.inverse()?;
    let product = *deformation * inverse * deformation.transpose();
    Some((product + product.transpose()).scale(0.5))
}

/// Symmetric positive-definite square root by cyclic Jacobi rotations.
// The rotation writes two rows and two columns by index, which an iterator
// cannot express without aliasing.
#[allow(clippy::needless_range_loop)]
fn symmetric_sqrt(matrix: &Mat3) -> Option<Mat3> {
    let rows = matrix.rows;
    let mut a = [
        [
            rows[0][0],
            0.5 * (rows[0][1] + rows[1][0]),
            0.5 * (rows[0][2] + rows[2][0]),
        ],
        [
            0.5 * (rows[0][1] + rows[1][0]),
            rows[1][1],
            0.5 * (rows[1][2] + rows[2][1]),
        ],
        [
            0.5 * (rows[0][2] + rows[2][0]),
            0.5 * (rows[1][2] + rows[2][1]),
            rows[2][2],
        ],
    ];
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale == 0.0 {
        return Some(Mat3::ZERO);
    }
    for _ in 0..64 {
        let mut best = (0, 1);
        let mut largest = a[0][1].abs();
        for (p, q) in [(0, 2), (1, 2)] {
            if a[p][q].abs() > largest {
                largest = a[p][q].abs();
                best = (p, q);
            }
        }
        let (p, q) = best;
        if largest <= 1e-15 * scale {
            break;
        }
        let off = a[p][q];
        let theta = (a[q][q] - a[p][p]) / (2.0 * off);
        let tangent = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let cosine = 1.0 / (tangent * tangent + 1.0).sqrt();
        let sine = tangent * cosine;
        a[p][p] -= tangent * off;
        a[q][q] += tangent * off;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_kp = cosine * akp - sine * akq;
                let new_kq = sine * akp + cosine * akq;
                a[k][p] = new_kp;
                a[p][k] = new_kp;
                a[k][q] = new_kq;
                a[q][k] = new_kq;
            }
        }
        for row in &mut vectors {
            let vp = row[p];
            let vq = row[q];
            row[p] = cosine * vp - sine * vq;
            row[q] = sine * vp + cosine * vq;
        }
    }
    let mut roots = [0.0_f64; 3];
    for (index, root) in roots.iter_mut().enumerate() {
        let eigenvalue = a[index][index];
        if eigenvalue < -1e-12 * scale {
            return None;
        }
        *root = eigenvalue.max(0.0).sqrt();
    }
    let mut root = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut value = 0.0;
            for k in 0..3 {
                value += vectors[i][k] * roots[k] * vectors[j][k];
            }
            root[i][j] = value;
        }
    }
    Some(Mat3::from_rows([
        [
            root[0][0],
            0.5 * (root[0][1] + root[1][0]),
            0.5 * (root[0][2] + root[2][0]),
        ],
        [
            0.5 * (root[0][1] + root[1][0]),
            root[1][1],
            0.5 * (root[1][2] + root[2][1]),
        ],
        [
            0.5 * (root[0][2] + root[2][0]),
            0.5 * (root[1][2] + root[2][1]),
            root[2][2],
        ],
    ]))
}

/// Matrix exponential by scaling and squaring with a Taylor series.
fn matrix_exp(matrix: Mat3) -> Mat3 {
    let norm = matrix.frobenius_squared().sqrt();
    let mut squarings = 0_u32;
    let mut scale = 1.0_f64;
    while norm / scale > 0.25 && squarings < 32 {
        scale *= 2.0;
        squarings += 1;
    }
    let scaled = matrix.scale(1.0 / scale);
    let mut result = Mat3::IDENTITY;
    let mut term = Mat3::IDENTITY;
    for order in 1..=16 {
        term = (term * scaled).scale(1.0 / order as f64);
        result = result + term;
    }
    for _ in 0..squarings {
        result = result * result;
    }
    result
}

/// Run configuration for the plastic solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticConfig {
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

impl PlasticConfig {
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

/// Per-step audit of a plastic run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Time at which the reported particle velocity, kinetic energy and
    /// `max_speed` are evaluated (s): `time − dt/2` after a step, `time` before
    /// the first step (the leapfrog shadow velocity).
    pub velocity_time: f64,
    /// Mean axial (Kirchhoff) stress over the body along the loading axis (Pa).
    pub mean_axial_stress: f64,
    /// Largest axial Kirchhoff stress along the loading axis (Pa).
    pub max_axial_stress: f64,
    /// Mean von Mises equivalent stress over the body (Pa).
    pub mean_equivalent_stress: f64,
    /// Kinetic energy `Σ ½ m |v|²` (J).
    pub kinetic_energy: f64,
    /// Stored elastic energy `Σ ψ(F_e) V₀` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `−Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Accumulated internal (plastic) dissipation `Σ ∫ (σ_y + H α) dα V₀` (J).
    pub dissipated: f64,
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
    /// Largest particle speed (m/s).
    pub max_speed: f64,
    /// Compensated total mass (kg).
    pub mass: f64,
}

/// A J2 plastic MPM body.
#[derive(Clone, Debug, PartialEq)]
pub struct PlasticBody {
    grid: NodeGrid,
    material: J2Plasticity,
    particles: Vec<Particle>,
    states: Vec<PlasticState>,
    config: PlasticConfig,
    time: f64,
    velocity_time: f64,
    steps: usize,
    primed: bool,
    plastic_dissipation: f64,
    grip_kinetic_work: f64,
    grip_override_work: f64,
    external_work: f64,
}

impl PlasticBody {
    /// Assembles a plastic body from the material and initial particles.
    pub fn new(
        geometry: Grid3D,
        material: J2Plasticity,
        particles: Vec<Particle>,
        config: PlasticConfig,
    ) -> Self {
        let states = vec![PlasticState::virgin(); particles.len()];
        Self {
            grid: NodeGrid::new(geometry),
            material,
            particles,
            states,
            config,
            time: 0.0,
            velocity_time: 0.0,
            steps: 0,
            primed: false,
            plastic_dissipation: 0.0,
            grip_kinetic_work: 0.0,
            grip_override_work: 0.0,
            external_work: 0.0,
        }
    }

    /// The plastic material.
    pub fn material(&self) -> &J2Plasticity {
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

    /// The run configuration.
    pub fn config(&self) -> &PlasticConfig {
        &self.config
    }

    /// Mutable run configuration, for changing the grips mid-run.
    pub fn config_mut(&mut self) -> &mut PlasticConfig {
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

    /// Accumulated internal (plastic) dissipation (J).
    pub fn dissipated(&self) -> f64 {
        self.plastic_dissipation
    }

    /// Accumulated plastic dissipation (J).
    pub fn plastic_dissipation(&self) -> f64 {
        self.plastic_dissipation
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
        for (particle, state) in self.particles.iter().zip(&self.states) {
            kinetic.add(particle.kinetic_energy());
            elastic.add(
                self.material
                    .stored_energy_density(state, &particle.deformation)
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

    /// Stored elastic energy `Σ ψ(F_e) V₀` (J).
    pub fn elastic_energy(&self) -> f64 {
        self.energies()[1]
    }

    /// Advances one step.
    pub fn step(&mut self) -> Result<PlasticReport, PlasticityError> {
        self.prime()?;
        self.scatter()?;
        self.update_grid();
        self.gather()?;
        self.update_plasticity()?;
        self.time += self.config.dt;
        self.steps += 1;
        self.velocity_time = self.time - 0.5 * self.config.dt;
        Ok(self.report())
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<PlasticReport, PlasticityError> {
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

    /// Reuses the exact mass/momentum scatter, then replaces the force with the
    /// returned Kirchhoff stress from the plastic state.
    fn scatter(&mut self) -> Result<ScatterAudit, PlasticityError> {
        let audit = transfer::scatter(
            &self.particles,
            &mut self.grid,
            self.material.elastic(),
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
        for (index, (particle, state)) in self.particles.iter().zip(&self.states).enumerate() {
            let stress = self
                .material
                .stress(state, &particle.deformation)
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

    fn update_plasticity(&mut self) -> Result<(), PlasticityError> {
        let mut dissipation = Kahan::new();
        dissipation.add(self.plastic_dissipation);
        for (index, (particle, state)) in self
            .particles
            .iter()
            .zip(self.states.iter_mut())
            .enumerate()
        {
            let update = self
                .material
                .return_map(state, &particle.deformation)
                .ok_or(PlasticityError::InvertedParticle(index))?;
            if !update
                .stress
                .rows
                .iter()
                .all(|row| row.iter().all(|v| v.is_finite()))
            {
                return Err(PlasticityError::NonFiniteState(index));
            }
            dissipation.add(update.plastic_dissipation * particle.rest_volume);
        }
        self.plastic_dissipation = dissipation.value();
        Ok(())
    }

    /// Snapshot of the current state without advancing time.
    pub fn report(&self) -> PlasticReport {
        let [kinetic, elastic, gravitational, dissipated] = self.energies();
        let axis = self.config.axis.min(2);
        let mut axial_total = Kahan::new();
        let mut equivalent_total = Kahan::new();
        let mut volume_total = Kahan::new();
        let mut plastic_total = Kahan::new();
        let mut max_axial: f64 = 0.0;
        let mut max_plastic: f64 = 0.0;
        let mut max_speed: f64 = 0.0;
        for (particle, state) in self.particles.iter().zip(&self.states) {
            if let Some(stress) = self.material.stress(state, &particle.deformation) {
                let deviator = deviatoric(&stress);
                let equivalent = (1.5 * deviator.frobenius_squared()).sqrt();
                let axial = stress.rows[axis][axis];
                axial_total.add(axial * particle.rest_volume);
                equivalent_total.add(equivalent * particle.rest_volume);
                max_axial = max_axial.max(axial);
            }
            volume_total.add(particle.rest_volume);
            plastic_total.add(state.equivalent_plastic_strain);
            max_plastic = max_plastic.max(state.equivalent_plastic_strain);
            max_speed = max_speed.max(norm(particle.velocity));
        }
        let volume = volume_total.value().max(f64::MIN_POSITIVE);
        PlasticReport {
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
            grip_kinetic_work: self.grip_kinetic_work,
            grip_override_work: self.grip_override_work,
            external_work: self.external_work,
            mean_plastic_strain: plastic_total.value() / self.particles.len().max(1) as f64,
            max_plastic_strain: max_plastic,
            max_speed,
            mass: self.mass(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{J2Plasticity, PlasticState, PlasticityError};
    use crate::mat3::Mat3;

    fn material() -> J2Plasticity {
        J2Plasticity::from_youngs(1.0e5, 0.3, 1000.0, 1.0e3, 50.0).unwrap()
    }

    #[test]
    fn rejects_invalid_parameters() {
        let elastic = crate::material::NeoHookean::from_youngs(1.0e5, 0.3, 1000.0).unwrap();
        assert_eq!(
            J2Plasticity::new(elastic, 0.0, 0.0),
            Err(PlasticityError::NonPositiveYieldStress)
        );
        assert_eq!(
            J2Plasticity::new(elastic, 1.0e3, -1.0),
            Err(PlasticityError::InvalidHardening)
        );
        assert_eq!(
            J2Plasticity::new(elastic, 1.0e3, f64::NAN),
            Err(PlasticityError::InvalidHardening)
        );
    }

    #[test]
    fn elastic_below_yield_leaves_the_plastic_state_virgin() {
        let material = material();
        let mut state = PlasticState::virgin();
        let strain = 0.005; // 0.5 %, below the 1 % yield strain
        let deformation = Mat3::diag([1.0 + strain, 1.0 - 0.3 * strain, 1.0 - 0.3 * strain]);
        let update = material.return_map(&mut state, &deformation).unwrap();
        assert!(!update.yielded);
        assert_eq!(state.plastic_deformation, Mat3::IDENTITY);
        assert!(state.equivalent_plastic_strain == 0.0);
        assert!(update.delta_alpha == 0.0);
        assert!(update.plastic_dissipation == 0.0);
    }

    #[test]
    fn plastic_flow_is_incompressible_and_returns_to_the_yield_surface() {
        let material = material();
        let mut state = PlasticState::virgin();
        let strain = 0.02;
        let deformation = Mat3::diag([1.0 + strain, 1.0 - 0.5 * strain, 1.0 - 0.5 * strain]);
        let update = material.return_map(&mut state, &deformation).unwrap();
        assert!(update.yielded);
        assert!(
            (state.plastic_deformation.determinant() - 1.0).abs() < 1e-12,
            "plastic determinant {}",
            state.plastic_deformation.determinant()
        );
        let yield_stress = material.current_yield_stress(&state);
        let deviator = super::deviatoric(&update.stress);
        let equivalent = (1.5 * deviator.frobenius_squared()).sqrt();
        assert!(
            (equivalent - yield_stress).abs() < 1e-6 * yield_stress,
            "equivalent stress {equivalent} vs yield {yield_stress}"
        );
        assert!(update.plastic_dissipation > 0.0);
    }

    #[test]
    fn rotation_before_and_after_yielding_is_objective() {
        let material = material();
        let angle: f64 = 0.7;
        let rotation = Mat3::from_rows([
            [angle.cos(), -angle.sin(), 0.0],
            [angle.sin(), angle.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let stretch = Mat3::diag([1.02, 1.0 - 0.01, 1.0 - 0.01]);
        let mut unrotated = PlasticState::virgin();
        let a = material.return_map(&mut unrotated, &stretch).unwrap();
        let mut rotated_state = PlasticState::virgin();
        let b = material
            .return_map(&mut rotated_state, &(rotation * stretch))
            .unwrap();
        // The rotated stress is R τ Rᵀ.
        let expected = rotation * a.stress * rotation.transpose();
        for (row_b, row_expected) in b.stress.rows.iter().zip(expected.rows) {
            for (value, expected_value) in row_b.iter().zip(row_expected) {
                assert!(
                    (value - expected_value).abs() < 1e-9 * a.stress.frobenius_squared().sqrt(),
                    "{value} vs {expected_value}"
                );
            }
        }
        assert!((a.delta_alpha - b.delta_alpha).abs() < 1e-12);
    }
}
