//! Material points: the state a particle carries between transfers.
//!
//! A particle is a lumped sample of a continuum body: it holds mass, its rest
//! volume, position and velocity, plus the deformation gradient `F` that
//! measures how the material around it has been stretched and rotated since
//! the reference configuration. MPM's whole point is that this state moves
//! freely — no mesh distortion, no remeshing — while the background grid is
//! rebuilt every step from scratch.
//!
//! The optional affine matrix is the APIC sub-grid velocity gradient
//! `C = ∂v/∂x` at the particle. PIC ignores it; APIC uses it to carry the
//! linear part of the velocity field back to the grid, which is what removes
//! most of PIC's numerical damping.

use std::fmt;

use crate::mat3::Mat3;

/// Errors from building a particle body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyError {
    /// The requested body has zero or negative extent on some axis.
    EmptyExtent,
    /// Particle spacing must be positive.
    InvalidSpacing,
    /// Density must be positive.
    InvalidDensity,
    /// The particle lattice cannot fit in memory.
    TooManyParticles,
    /// The requested dimensions and density produce a non-physical particle.
    InvalidParticleMass,
}

impl fmt::Display for BodyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            BodyError::EmptyExtent => "body extent must be positive on every axis",
            BodyError::InvalidSpacing => "particle spacing must be positive",
            BodyError::InvalidDensity => "density must be positive",
            BodyError::TooManyParticles => "particle lattice exceeds available capacity",
            BodyError::InvalidParticleMass => {
                "particle mass and volume must be finite and positive"
            }
        };
        f.write_str(text)
    }
}

impl std::error::Error for BodyError {}

/// One material point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    /// Current position (m).
    pub position: [f64; 3],
    /// Velocity (m/s).
    pub velocity: [f64; 3],
    /// Mass (kg), constant in time.
    pub mass: f64,
    /// Reference volume (m³), constant in time.
    pub rest_volume: f64,
    /// Deformation gradient `F = ∂x/∂X` from the reference configuration.
    pub deformation: Mat3,
    /// APIC affine velocity gradient `C = ∂v/∂x` (1/s).
    pub affine: Mat3,
}

impl Particle {
    /// A particle at rest in the reference configuration.
    pub fn at_rest(position: [f64; 3], mass: f64, rest_volume: f64) -> Self {
        Self {
            position,
            velocity: [0.0; 3],
            mass,
            rest_volume,
            deformation: Mat3::IDENTITY,
            affine: Mat3::ZERO,
        }
    }

    /// Kinetic energy `½ m |v|²` (J).
    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.mass
            * (self.velocity[0] * self.velocity[0]
                + self.velocity[1] * self.velocity[1]
                + self.velocity[2] * self.velocity[2])
    }

    /// Jacobian `J = det F`; `1` in the reference configuration.
    pub fn jacobian(&self) -> f64 {
        self.deformation.determinant()
    }

    /// Whether the deformation gradient is finite and orientation-preserving.
    pub fn is_invertible(&self) -> bool {
        let jacobian = self.jacobian();
        jacobian.is_finite() && jacobian > 0.0
    }
}

/// Fills a cuboid with a lattice of material points.
///
/// `spacing` is the target particle spacing along each axis; the actual
/// counts are `max(1, round(L / spacing))` so the lattice always spans the
/// box exactly. Every particle gets an equal share `V / N` of the box volume,
/// which is what makes the discrete mass `ρ V` exact.
pub fn block(
    low: [f64; 3],
    high: [f64; 3],
    spacing: f64,
    density: f64,
) -> Result<Vec<Particle>, BodyError> {
    if !density.is_finite() || density <= 0.0 {
        return Err(BodyError::InvalidDensity);
    }
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(BodyError::InvalidSpacing);
    }
    let mut counts = [0_usize; 3];
    let mut step = [0.0; 3];
    let mut volume = 1.0;
    for axis in 0..3 {
        let extent = high[axis] - low[axis];
        if !extent.is_finite() || extent <= 0.0 {
            return Err(BodyError::EmptyExtent);
        }
        counts[axis] = ((extent / spacing).round() as usize).max(1);
        step[axis] = extent / counts[axis] as f64;
        volume *= extent;
    }
    let total = counts
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or(BodyError::TooManyParticles)?;
    let rest_volume = volume / total as f64;
    let mass = density * rest_volume;
    if !(mass.is_finite() && mass > 0.0 && rest_volume.is_finite() && rest_volume > 0.0) {
        return Err(BodyError::InvalidParticleMass);
    }
    let mut particles = Vec::new();
    particles
        .try_reserve_exact(total)
        .map_err(|_| BodyError::TooManyParticles)?;
    for k in 0..counts[2] {
        for j in 0..counts[1] {
            for i in 0..counts[0] {
                let position = [
                    low[0] + (i as f64 + 0.5) * step[0],
                    low[1] + (j as f64 + 0.5) * step[1],
                    low[2] + (k as f64 + 0.5) * step[2],
                ];
                particles.push(Particle::at_rest(position, mass, rest_volume));
            }
        }
    }
    Ok(particles)
}

#[cfg(test)]
mod tests {
    use super::{BodyError, block};

    #[test]
    fn block_mass_is_density_times_volume() {
        let particles = block([0.0; 3], [0.2, 0.1, 0.1], 0.025, 1000.0).unwrap();
        assert_eq!(particles.len(), 8 * 4 * 4);
        let mass: f64 = particles.iter().map(|p| p.mass).sum();
        assert!((mass - 1000.0 * 0.002).abs() < 1e-15);
        let volume: f64 = particles.iter().map(|p| p.rest_volume).sum();
        assert!((volume - 0.002).abs() < 1e-16);
    }

    #[test]
    fn single_particle_axis_still_spans_the_box() {
        let particles = block([1.0, 0.0, 0.0], [1.01, 0.01, 0.01], 0.1, 1.0).unwrap();
        assert_eq!(particles.len(), 1);
        assert!((particles[0].position[0] - 1.005).abs() < 1e-15);
    }

    #[test]
    fn rejects_unrepresentable_particle_lattices() {
        for high in [[1.0; 3], [1.0, 1e-30, 1e-30]] {
            assert_eq!(
                block([0.0; 3], high, 1e-30, 1.0),
                Err(BodyError::TooManyParticles)
            );
        }
        assert_eq!(
            block([0.0; 3], [2.0; 3], 2.0, f64::MAX),
            Err(BodyError::InvalidParticleMass)
        );
    }

    #[test]
    fn rejects_degenerate_input() {
        assert_eq!(
            block([0.0; 3], [0.0; 3], 0.1, 1.0),
            Err(BodyError::EmptyExtent)
        );
        assert_eq!(
            block([0.0; 3], [1.0; 3], 0.0, 1.0),
            Err(BodyError::InvalidSpacing)
        );
        assert_eq!(
            block([0.0; 3], [1.0; 3], 0.1, -1.0),
            Err(BodyError::InvalidDensity)
        );
    }
}
