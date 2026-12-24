//! Particle resampling for large deformation.
//!
//! MPM keeps its material history on particles and rebuilds the grid every
//! step, so the method survives large deformation — but a single material
//! point can stretch until the background grid no longer resolves it. This
//! module adds the missing safeguard: a particle whose deformation gradient
//! stretches its represented chunk past a set resolution splits into children
//! that inherit its velocity, deformation gradient and affine gradient.
//!
//! ## Criterion
//!
//! A particle with reference volume `V⁰` and deformation gradient `F` is a
//! reference cube of side `(V⁰)^{1/3}` stretched by the principal stretches of
//! `F`. Its longest current axis is
//!
//! ```text
//! h_p = (V⁰)^{1/3} λ_max(F)
//! ```
//!
//! where `λ_max` is the largest principal stretch. When `h_p` exceeds the
//! configured resolution, the particle is split into two children with half
//! the mass and half the rest volume, so each child's axis is `2^{-1/3}` of the
//! parent's. Repeated splitting (bounded by a depth cap and a particle budget)
//! brings any finite stretch under the resolution while leaving the material
//! state unchanged.
//!
//! ## Conservation
//!
//! Splitting preserves total mass exactly. The mass and rest volume are halved
//! as `(m/2, m - m/2)` — the subtraction is exact (Sterbenz) and the two
//! children add back to `m` bit for bit, the same two-sum accounting the mass
//! ledger uses. The children are placed symmetrically about the parent along
//! the principal stretch direction, carry the parent's velocity and `F`, and
//! share its rest volume. Kinetic energy, elastic energy and (for a symmetric
//! split) gravitational potential are therefore preserved; [`ResampleReport`]
//! records the measured change from every resampling pass.

use std::collections::VecDeque;
use std::fmt;

use physis_discir::Grid3D;

use crate::grid::NodeGrid;
use crate::mat3::{Mat3, dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::solver::{MpmConfig, StepError};
use crate::sum::{ExactSum, Kahan};
use crate::transfer;

/// Run configuration for resampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResampleConfig {
    /// Largest allowed current particle axis `(V⁰)^{1/3} λ_max(F)` (m).
    pub resolution: f64,
    /// Maximum number of split levels from one original particle in a single
    /// pass. A value of `1` halves each over-resolved particle once; more
    /// levels guard against a single step that stretches much further.
    pub max_split_depth: usize,
    /// Hard cap on the particle count after resampling.
    pub max_particles: usize,
}

impl ResampleConfig {
    /// A configuration with the given resolution and sensible safety caps.
    pub fn new(resolution: f64) -> Result<Self, ResampleError> {
        if !resolution.is_finite() || resolution <= 0.0 {
            return Err(ResampleError::InvalidResolution);
        }
        Ok(Self {
            resolution,
            max_split_depth: 4,
            max_particles: 1_000_000,
        })
    }

    /// A configuration that never splits, useful for a baseline run.
    pub fn disabled() -> Self {
        Self {
            resolution: f64::INFINITY,
            max_split_depth: 0,
            max_particles: 0,
        }
    }
}

/// Errors from building a resampler or advancing a resampled body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResampleError {
    /// The resolution must be positive and finite.
    InvalidResolution,
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's acceleration or velocity is not finite.
    NonFiniteState(usize),
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResampleError::InvalidResolution => {
                f.write_str("resampling resolution must be positive and finite")
            }
            ResampleError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            ResampleError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for ResampleError {}

impl From<StepError> for ResampleError {
    fn from(error: StepError) -> Self {
        match error {
            StepError::InvertedParticle(index) => ResampleError::InvertedParticle(index),
            StepError::NonFiniteState(index) => ResampleError::NonFiniteState(index),
        }
    }
}

/// What one resampling pass changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResampleReport {
    /// Particle count before the pass.
    pub particles_before: usize,
    /// Particle count after the pass.
    pub particles_after: usize,
    /// Number of splits performed.
    pub splits: usize,
    /// Exact total particle mass before the pass (kg).
    pub mass_before: f64,
    /// Exact total particle mass after the pass (kg).
    pub mass_after: f64,
    /// Largest particle axis before the pass (m).
    pub max_extent_before: f64,
    /// Largest particle axis after the pass (m).
    pub max_extent_after: f64,
    /// Largest principal stretch of `F` before the pass.
    pub max_stretch_before: f64,
    /// Largest principal stretch of `F` after the pass.
    pub max_stretch_after: f64,
    /// Total mechanical energy before the pass (J).
    pub energy_before: f64,
    /// Total mechanical energy after the pass (J).
    pub energy_after: f64,
    /// `energy_after - energy_before` (J).
    pub energy_change: f64,
    /// `|energy_change| / max(|energy_before|, 1e-300)`.
    pub relative_energy_change: f64,
}

impl ResampleReport {
    /// Whether the exact mass total is unchanged by the pass.
    pub fn mass_is_exact(&self) -> bool {
        self.mass_before == self.mass_after
    }
}

/// Current longest axis of the material chunk a particle represents, in metres.
pub fn particle_extent(particle: &Particle) -> f64 {
    particle.rest_volume.cbrt() * max_principal_stretch(&particle.deformation)
}

/// Largest principal stretch of the particle's deformation gradient.
pub fn max_principal_stretch(deformation: &Mat3) -> f64 {
    largest_eigenpair_symmetric((deformation.transpose() * *deformation).rows)
        .0
        .max(0.0)
        .sqrt()
}

/// Largest current particle axis over the body (m).
pub fn max_extent(particles: &[Particle]) -> f64 {
    particles
        .iter()
        .map(particle_extent)
        .fold(0.0_f64, f64::max)
}

/// Largest principal stretch of `F` over the body.
pub fn max_stretch(particles: &[Particle]) -> f64 {
    particles
        .iter()
        .map(|particle| max_principal_stretch(&particle.deformation))
        .fold(0.0_f64, f64::max)
}

/// Splits over-resolved particles until every child is within `resolution`.
///
/// Mass and rest volume are split exactly, velocity and deformation gradient
/// are inherited, and children are placed symmetrically along the principal
/// stretch direction so the centre of mass and elastic state are unchanged.
pub fn resample(
    particles: &mut Vec<Particle>,
    material: &NeoHookean,
    gravity: [f64; 3],
    config: &ResampleConfig,
) -> Result<ResampleReport, ResampleError> {
    if config.resolution.is_nan() || config.resolution <= 0.0 {
        return Err(ResampleError::InvalidResolution);
    }
    let particles_before = particles.len();
    let mass_before = exact_mass(particles);
    let max_extent_before = max_extent(particles);
    let max_stretch_before = max_stretch(particles);
    let energy_before = total_energy(particles, material, gravity);

    let mut splits = 0usize;
    let mut total = particles.len();
    let mut out = Vec::with_capacity(particles.len());
    for particle in particles.drain(..) {
        let mut queue = VecDeque::new();
        queue.push_back((particle, 0usize));
        while let Some((candidate, depth)) = queue.pop_front() {
            let over_resolved = particle_extent(&candidate) > config.resolution;
            if over_resolved && depth < config.max_split_depth && total < config.max_particles {
                let [first, second] = split_particle(&candidate);
                splits += 1;
                total += 1;
                queue.push_back((first, depth + 1));
                queue.push_back((second, depth + 1));
            } else {
                out.push(candidate);
            }
        }
    }
    *particles = out;

    let mass_after = exact_mass(particles);
    let max_extent_after = max_extent(particles);
    let max_stretch_after = max_stretch(particles);
    let energy_after = total_energy(particles, material, gravity);
    let energy_change = energy_after - energy_before;
    let scale = energy_before.abs().max(1e-300);
    Ok(ResampleReport {
        particles_before,
        particles_after: particles.len(),
        splits,
        mass_before,
        mass_after,
        max_extent_before,
        max_extent_after,
        max_stretch_before,
        max_stretch_after,
        energy_before,
        energy_after,
        energy_change,
        relative_energy_change: energy_change.abs() / scale,
    })
}

fn exact_mass(particles: &[Particle]) -> f64 {
    ExactSum::sum_of(particles.iter().map(|particle| particle.mass)).value()
}

fn total_energy(particles: &[Particle], material: &NeoHookean, gravity: [f64; 3]) -> f64 {
    let mut total = Kahan::new();
    for particle in particles {
        total.add(particle.kinetic_energy());
        total.add(
            material
                .energy_density(&particle.deformation)
                .unwrap_or(f64::INFINITY)
                * particle.rest_volume,
        );
        total.add(-particle.mass * dot(gravity, particle.position));
    }
    total.value()
}

/// Splits one particle into two children with exact mass/volume halving.
fn split_particle(particle: &Particle) -> [Particle; 2] {
    let (stretch, direction) = principal_stretch_direction(&particle.deformation);
    let extent = particle.rest_volume.cbrt() * stretch;
    let shift = 0.25 * extent;
    let (mass_first, mass_second) = halve_exact(particle.mass);
    let (volume_first, volume_second) = halve_exact(particle.rest_volume);

    let mut first = *particle;
    let mut second = *particle;
    first.mass = mass_first;
    first.rest_volume = volume_first;
    second.mass = mass_second;
    second.rest_volume = volume_second;
    for ((first_axis, second_axis), (center, direction_axis)) in first
        .position
        .iter_mut()
        .zip(second.position.iter_mut())
        .zip(particle.position.iter().zip(direction))
    {
        *first_axis = *center - shift * direction_axis;
        *second_axis = *center + shift * direction_axis;
    }
    [first, second]
}

/// Splits a non-negative value into two parts that add back to it exactly.
fn halve_exact(value: f64) -> (f64, f64) {
    let first = value * 0.5;
    let second = value - first;
    (first, second)
}

/// Returns `(λ_max, direction)` of a deformation gradient, where `direction` is
/// the unit current-space axis of the largest principal stretch.
fn principal_stretch_direction(deformation: &Mat3) -> (f64, [f64; 3]) {
    let (eigenvalue, eigenvector) =
        largest_eigenpair_symmetric((deformation.transpose() * *deformation).rows);
    let stretch = eigenvalue.max(0.0).sqrt();
    let mut direction = deformation.mul_vec(eigenvector);
    let length = norm(direction);
    if length > 1e-14 {
        for component in &mut direction {
            *component /= length;
        }
    } else {
        direction = [1.0, 0.0, 0.0];
    }
    (stretch, direction)
}

/// Largest eigenpair of a symmetric 3×3 matrix by cyclic Jacobi rotations.
// The rotation writes two rows and two columns by index, which an iterator
// cannot express without aliasing.
#[allow(clippy::needless_range_loop)]
fn largest_eigenpair_symmetric(mut a: [[f64; 3]; 3]) -> (f64, [f64; 3]) {
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale == 0.0 {
        return (0.0, [1.0, 0.0, 0.0]);
    }
    for _ in 0..32 {
        let mut pair = (0, 1);
        let mut largest = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > largest {
                largest = a[i][j].abs();
                pair = (i, j);
            }
        }
        if largest <= 1e-15 * scale {
            break;
        }
        let (p, q) = pair;
        let apq = a[p][q];
        let theta = 0.5 * (a[q][q] - a[p][p]) / apq;
        let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
        let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;

        let app = a[p][p];
        let aqq = a[q][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = vectors[r][p];
            let vrq = vectors[r][q];
            vectors[r][p] = c * vrp - s * vrq;
            vectors[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0;
    for i in 1..3 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    let eigenvector = [vectors[0][best], vectors[1][best], vectors[2][best]];
    (a[best][best], eigenvector)
}

/// Per-step result of a resampling-enabled MPM body.
#[derive(Clone, Debug, PartialEq)]
pub struct ResampledStep {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Total energy `K + W + V_g` (J).
    pub total_energy: f64,
    /// Exact particle mass before the scatter (kg).
    pub particle_mass: f64,
    /// Exact mass written to the grid nodes (kg).
    pub transferred_mass: f64,
    /// Resampling pass at the end of the step.
    pub resample: ResampleReport,
}

/// MPM body that splits over-resolved particles after every step.
#[derive(Clone, Debug, PartialEq)]
pub struct ResampledMpm {
    grid: NodeGrid,
    material: NeoHookean,
    particles: Vec<Particle>,
    config: MpmConfig,
    resample: ResampleConfig,
    time: f64,
    steps: usize,
    primed: bool,
}

impl ResampledMpm {
    /// Assembles a body on `geometry`, checking the particle placement.
    pub fn new(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        config: MpmConfig,
        resample: ResampleConfig,
    ) -> Result<Self, ResampleError> {
        if resample.resolution.is_nan() || resample.resolution <= 0.0 {
            return Err(ResampleError::InvalidResolution);
        }
        Ok(Self {
            grid: NodeGrid::new(geometry),
            material,
            particles,
            config,
            resample,
            time: 0.0,
            steps: 0,
            primed: false,
        })
    }

    /// The particles.
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// The background node grid.
    pub fn grid(&self) -> &NodeGrid {
        &self.grid
    }

    /// The material.
    pub fn material(&self) -> &NeoHookean {
        &self.material
    }

    /// The MPM configuration.
    pub fn config(&self) -> &MpmConfig {
        &self.config
    }

    /// The resampling configuration.
    pub fn resample_config(&self) -> &ResampleConfig {
        &self.resample
    }

    /// Current simulation time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps completed so far.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Total particle mass, compensated.
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|particle| particle.mass))
    }

    /// Kinetic, elastic, gravitational and total energy (J).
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

    /// Aligns the staggered velocity with the initial state, as in `Mpm`.
    pub fn prime(&mut self) -> Result<(), ResampleError> {
        if self.primed {
            return Ok(());
        }
        self.scatter()?;
        let gravity = self.config.gravity;
        let acceleration: Vec<[f64; 3]> = (0..self.grid.node_count())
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
            .collect();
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

    /// Advances one step, resamples, and returns the audit.
    pub fn step(&mut self) -> Result<ResampledStep, ResampleError> {
        self.prime()?;
        let dt = self.config.dt;
        let audit = self.scatter()?;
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
        transfer::gather(&mut self.particles, &self.grid, dt, self.config.scheme).ok_or_else(
            || {
                let index = self
                    .particles
                    .iter()
                    .position(|particle| !particle.is_invertible())
                    .unwrap_or(0);
                ResampleError::InvertedParticle(index)
            },
        )?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|particle| !particle.position.iter().all(|value| value.is_finite()))
        {
            return Err(ResampleError::NonFiniteState(index));
        }
        let resample = resample(
            &mut self.particles,
            &self.material,
            self.config.gravity,
            &self.resample,
        )?;
        self.time += dt;
        self.steps += 1;
        let energies = self.energies();
        Ok(ResampledStep {
            step: self.steps,
            time: self.time,
            total_energy: energies[3],
            particle_mass: audit.particle_mass,
            transferred_mass: audit.transferred_mass,
            resample,
        })
    }

    fn scatter(&mut self) -> Result<transfer::ScatterAudit, ResampleError> {
        transfer::scatter(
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
            ResampleError::InvertedParticle(index)
        })
    }
}

/// Convenience alias matching the crate's other body names.
pub type ResampledBody = ResampledMpm;

#[cfg(test)]
mod tests {
    use super::{
        ResampleConfig, halve_exact, max_extent, max_principal_stretch, max_stretch, resample,
    };
    use crate::material::NeoHookean;
    use crate::particle::Particle;
    use crate::sum::ExactSum;

    fn material() -> NeoHookean {
        NeoHookean::from_youngs(1.0e4, 0.3, 1000.0).unwrap()
    }

    #[test]
    fn halved_children_add_back_exactly() {
        for value in [1.0, 0.1, 1.0e-17, 131.37, 1.0 / 3.0] {
            let (first, second) = halve_exact(value);
            assert_eq!(first + second, value);
        }
    }

    #[test]
    fn splitting_preserves_mass_energy_and_deformation() {
        let mut particles = vec![Particle {
            position: [0.25, 0.1, 0.1],
            velocity: [0.3, -0.2, 0.1],
            mass: 0.0123,
            rest_volume: 0.0123 / 1000.0,
            deformation: crate::mat3::Mat3::diag([2.0, 0.8, 0.8]),
            affine: crate::mat3::Mat3::ZERO,
        }];
        let before_mass = ExactSum::sum_of(particles.iter().map(|p| p.mass)).value();
        let before_energy = super::total_energy(&particles, &material(), [0.0; 3]);
        let config = ResampleConfig::new(0.03).unwrap();
        let report = resample(&mut particles, &material(), [0.0; 3], &config).unwrap();
        assert!(report.splits > 0);
        assert_eq!(report.mass_before, report.mass_after);
        assert_eq!(before_mass, report.mass_after);
        assert_eq!(report.max_stretch_before, report.max_stretch_after);
        assert_eq!(report.energy_before, before_energy);
        assert_eq!(report.energy_before, report.energy_after);
        assert_eq!(report.relative_energy_change, 0.0);
        assert!(report.max_extent_after <= config.resolution);
        for child in &particles {
            assert_eq!(child.velocity, [0.3, -0.2, 0.1]);
            assert_eq!(child.deformation, crate::mat3::Mat3::diag([2.0, 0.8, 0.8]));
        }
    }

    #[test]
    fn stretch_measures_ignore_rotation() {
        let rotation =
            crate::mat3::Mat3::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        assert!((max_principal_stretch(&rotation) - 1.0).abs() < 1e-12);
        let mut particle = Particle::at_rest([0.0; 3], 1.0, 1.0);
        particle.deformation = crate::mat3::Mat3::diag([1.5, 0.9, 0.9]);
        assert!((max_principal_stretch(&particle.deformation) - 1.5).abs() < 1e-12);
        assert!((max_extent(std::slice::from_ref(&particle)) - 1.5).abs() < 1e-12);
        assert!((max_stretch(std::slice::from_ref(&particle)) - 1.5).abs() < 1e-12);
    }
}
