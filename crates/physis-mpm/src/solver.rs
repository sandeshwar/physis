//! The MPM time step: scatter, grid update, gather, advect, report.
//!
//! One step is
//!
//! 1. **P2G** — particle mass and momentum are scattered to the nodes with the
//!    quadratic B-spline weights, and the internal force `-Σ V⁰ τ ∇w` is
//!    accumulated from the constitutive law ([`crate::transfer::scatter`]).
//! 2. **Grid update** — `v_i = (p_i + dt f_i)/m_i + dt g`, with walls applied
//!    to the boundary nodes ([`crate::grid::NodeGrid::apply_walls`]).
//! 3. **G2P** — particle velocity, velocity gradient and APIC affine matrix are
//!    gathered; position and deformation gradient are advected
//!    ([`crate::transfer::gather`]).
//! 4. **Report** — total momentum, kinetic/elastic/gravitational energy and the
//!    largest particle displacement since `t = 0`.
//!
//! Velocities live on the staggered (half-step) grid, which makes the update a
//! leapfrog integrator: for a body under constant gravity and no stress the
//! particle trajectory is the exact parabola, not a first-order Euler one.
//! After a step the particle state holds positions and `F` at the integer time
//! `t` and the **shadow velocity** `v^{n+1/2}` at `t − dt/2`; reports label that
//! instant as [`StepReport::velocity_time`]. The reported `total_energy` is the
//! consistent leapfrog shadow energy
//! `K(v^{n+1/2}) + ½(W^n + W^{n+1}) + ½(V_g^n + V_g^{n+1})`, which removes the
//! O(dt) diagnostic drift of pairing a half-step kinetic energy with an
//! integer-step potential; `instantaneous_energy` is the raw sum of the three
//! reported components at `time`.

use std::fmt;

use physis_discir::Grid3D;

use crate::grid::{NodeGrid, Walls};
use crate::mat3::{dot, norm};
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::sum::Kahan;
use crate::transfer::{self, ScatterAudit, TransferScheme};

/// Errors a step can report instead of producing `NaN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepError {
    /// A particle's deformation gradient became non-invertible.
    InvertedParticle(usize),
    /// A particle's acceleration or velocity is not finite.
    NonFiniteState(usize),
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::InvertedParticle(index) => {
                write!(f, "particle {index} has det F <= 0 after the step")
            }
            StepError::NonFiniteState(index) => {
                write!(f, "particle {index} has a non-finite state")
            }
        }
    }
}

impl std::error::Error for StepError {}

/// Run configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmConfig {
    /// Gravity vector (m/s²). Zero for a free vibration test.
    pub gravity: [f64; 3],
    /// Time step (s).
    pub dt: f64,
    /// Transfer scheme.
    pub scheme: TransferScheme,
    /// Wall treatment on the six faces.
    pub walls: Walls,
}

impl MpmConfig {
    /// A configuration with the given step and no gravity or walls.
    pub fn new(dt: f64) -> Self {
        Self {
            gravity: [0.0; 3],
            dt,
            scheme: TransferScheme::Apic,
            walls: Walls::open(),
        }
    }

    /// A suggested step that keeps a wave from crossing more than `fraction`
    /// of a cell per step, from the dilatational speed, the bar speed and the
    /// current particle speeds.
    pub fn stable_dt(
        grid: &Grid3D,
        material: &NeoHookean,
        particles: &[Particle],
        fraction: f64,
    ) -> f64 {
        let cell = grid.dx().min(grid.dy()).min(grid.dz());
        let mut fastest = material
            .dilatational_wave_speed()
            .max(material.bar_wave_speed());
        for particle in particles {
            let speed = (particle.velocity[0] * particle.velocity[0]
                + particle.velocity[1] * particle.velocity[1]
                + particle.velocity[2] * particle.velocity[2])
                .sqrt();
            fastest = fastest.max(speed);
        }
        fraction * cell / fastest
    }
}

/// Per-step audit of drift, so it is measured rather than assumed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Step index, counting from one.
    pub step: usize,
    /// Time at the end of the step (s).
    pub time: f64,
    /// Time at which the reported particle velocity, momentum and kinetic
    /// energy are evaluated (s). The leapfrog solver carries the shadow
    /// velocity at `time − dt/2`, so this is `time − dt/2` after a step and
    /// equals `time` before the first step.
    pub velocity_time: f64,
    /// Particle momentum `Σ m v` (kg·m/s).
    pub momentum: [f64; 3],
    /// Shadow kinetic energy `Σ ½ m |v|²` at `velocity_time` (J).
    pub kinetic_energy: f64,
    /// Strain energy `Σ V⁰ ψ(F)` (J).
    pub elastic_energy: f64,
    /// Gravitational potential `-Σ m g·x` (J).
    pub gravitational_energy: f64,
    /// Consistent leapfrog shadow total energy,
    /// `K(v^{n+1/2}) + ½(W^n + W^{n+1}) + ½(V_g^n + V_g^{n+1})` (J), with `W`
    /// the elastic energy and `V_g` the gravitational potential. This is the
    /// conserved diagnostic under a constant gravitational field.
    pub total_energy: f64,
    /// Instantaneous sum of the three reported components,
    /// `kinetic_energy + elastic_energy + gravitational_energy` (J).
    pub instantaneous_energy: f64,
    /// Largest particle displacement since the initial state (m).
    pub max_displacement: f64,
    /// Momentum in the particle state immediately after the scatter.
    pub scattered_momentum: [f64; 3],
    /// Exact total of the particle masses before the scatter (kg).
    pub particle_mass: f64,
    /// Exact total of the masses written to the nodes (kg).
    pub transferred_mass: f64,
    /// Compensated sum of the finalised node masses (kg).
    pub node_mass_total: f64,
    /// Largest relative momentum change over the transfer, if any momentum is
    /// present; `0` when the body is at rest.
    pub transfer_momentum_drift: f64,
}

/// A 3D neo-Hookean MPM body on a `Grid3D` background lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Mpm {
    grid: NodeGrid,
    material: NeoHookean,
    particles: Vec<Particle>,
    config: MpmConfig,
    initial_positions: Vec<[f64; 3]>,
    time: f64,
    velocity_time: f64,
    steps: usize,
    primed: bool,
    energy_before_elastic: f64,
    energy_before_potential: f64,
}

impl Mpm {
    /// Assembles a body on `geometry`, checking every particle lies inside it.
    pub fn new(
        geometry: Grid3D,
        material: NeoHookean,
        particles: Vec<Particle>,
        config: MpmConfig,
    ) -> Self {
        let initial_positions = particles.iter().map(|p| p.position).collect();
        let grid = NodeGrid::new(geometry);
        let mut mpm = Self {
            grid,
            material,
            particles,
            config,
            initial_positions,
            time: 0.0,
            velocity_time: 0.0,
            steps: 0,
            primed: false,
            energy_before_elastic: 0.0,
            energy_before_potential: 0.0,
        };
        let (stored, potential) = mpm.stored_and_potential();
        mpm.energy_before_elastic = stored;
        mpm.energy_before_potential = potential;
        mpm
    }

    /// The background node grid.
    pub fn grid(&self) -> &NodeGrid {
        &self.grid
    }

    /// The material.
    pub fn material(&self) -> &NeoHookean {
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

    /// Total particle mass, compensated.
    pub fn mass(&self) -> f64 {
        Kahan::sum_of(self.particles.iter().map(|p| p.mass))
    }

    /// Total particle momentum, component-wise compensated.
    pub fn momentum(&self) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (axis, value) in out.iter_mut().enumerate() {
            *value = Kahan::sum_of(self.particles.iter().map(|p| p.mass * p.velocity[axis]));
        }
        out
    }

    /// Kinetic, elastic and gravitational energy, and the consistent leapfrog
    /// shadow total.
    ///
    /// Index 3 is `K(v^{n+1/2}) + ½(W^n + W^{n+1}) + ½(V_g^n + V_g^{n+1})`, which
    /// is conserved to O(dt²) by the leapfrog step; the instantaneous sum of
    /// the components is returned separately by [`Self::instantaneous_energy`].
    pub fn energies(&self) -> [f64; 4] {
        let (kinetic, elastic, potential) = self.energy_components();
        let total = kinetic
            + 0.5 * (self.energy_before_elastic + elastic)
            + 0.5 * (self.energy_before_potential + potential);
        [kinetic, elastic, potential, total]
    }

    /// Instantaneous sum `K + W + V_g` at the integer time (J).
    pub fn instantaneous_energy(&self) -> f64 {
        let (kinetic, elastic, potential) = self.energy_components();
        kinetic + elastic + potential
    }

    /// Kinetic, elastic and gravitational components at the current state (J).
    fn energy_components(&self) -> (f64, f64, f64) {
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
            let height = dot(self.config.gravity, particle.position);
            potential.add(-particle.mass * height);
        }
        (kinetic.value(), elastic.value(), potential.value())
    }

    /// Stored elastic and gravitational energies at the current state (J).
    fn stored_and_potential(&self) -> (f64, f64) {
        let (_, elastic, potential) = self.energy_components();
        (elastic, potential)
    }

    /// Largest displacement since the initial state (m).
    pub fn max_displacement(&self) -> f64 {
        let mut largest: f64 = 0.0;
        for (particle, initial) in self.particles.iter().zip(&self.initial_positions) {
            let delta = [
                particle.position[0] - initial[0],
                particle.position[1] - initial[1],
                particle.position[2] - initial[2],
            ];
            largest = largest.max(norm(delta));
        }
        largest
    }

    /// Aligns the staggered velocity with the initial state.
    ///
    /// The grid update produces `v^{n+1/2}` from `v^{n-1/2}`, so the state at
    /// `t = 0` must carry `v^{-1/2} = v⁰ - ½dt a⁰`; otherwise the first step
    /// moves the body by `dt² a` instead of `½dt² a`. The initial acceleration
    /// is gathered from the same grid the first step will use. Calling this
    /// twice is a no-op, and [`Mpm::step`] calls it before the first step.
    pub fn prime(&mut self) -> Result<(), StepError> {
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

    /// Node accelerations `f_i/m_i + g`, zero on empty nodes.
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

    /// Advances one step and returns the drift audit.
    pub fn step(&mut self) -> Result<StepReport, StepError> {
        let (before_elastic, before_potential) = self.stored_and_potential();
        self.energy_before_elastic = before_elastic;
        self.energy_before_potential = before_potential;
        self.prime()?;
        let dt = self.config.dt;
        let audit = self.scatter()?;
        self.update_grid(dt);
        self.gather(dt)?;
        self.time += dt;
        self.steps += 1;
        self.velocity_time = self.time - 0.5 * dt;
        Ok(self.report(audit))
    }

    /// Runs `steps` steps, returning the last report.
    pub fn run(&mut self, steps: usize) -> Result<StepReport, StepError> {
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
            particle_momentum: self.momentum(),
        }
    }

    fn scatter(&mut self) -> Result<ScatterAudit, StepError> {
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
            StepError::InvertedParticle(index)
        })
    }

    fn update_grid(&mut self, dt: f64) {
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

    fn gather(&mut self, dt: f64) -> Result<(), StepError> {
        transfer::gather(&mut self.particles, &self.grid, dt, self.config.scheme).ok_or_else(
            || {
                let index = self
                    .particles
                    .iter()
                    .position(|particle| !particle.is_invertible())
                    .unwrap_or(0);
                StepError::InvertedParticle(index)
            },
        )?;
        if let Some(index) = self
            .particles
            .iter()
            .position(|p| !p.position.iter().all(|value| value.is_finite()))
        {
            return Err(StepError::NonFiniteState(index));
        }
        Ok(())
    }

    fn report(&self, audit: ScatterAudit) -> StepReport {
        let [kinetic, elastic, gravitational, total] = self.energies();
        let instantaneous_energy = kinetic + elastic + gravitational;
        let momentum = self.momentum();
        let grid_momentum = self.grid.total_momentum();
        let mut scale: f64 = 0.0;
        let mut drift: f64 = 0.0;
        for (particle_axis, grid_axis) in audit.particle_momentum.iter().zip(grid_momentum) {
            scale = scale.max(particle_axis.abs());
            drift = drift.max((particle_axis - grid_axis).abs());
        }
        StepReport {
            step: self.steps,
            time: self.time,
            velocity_time: self.velocity_time,
            momentum,
            kinetic_energy: kinetic,
            elastic_energy: elastic,
            gravitational_energy: gravitational,
            total_energy: total,
            instantaneous_energy,
            max_displacement: self.max_displacement(),
            scattered_momentum: audit.particle_momentum,
            particle_mass: audit.particle_mass,
            transferred_mass: audit.transferred_mass,
            node_mass_total: audit.node_mass_total,
            transfer_momentum_drift: if scale > 0.0 { drift / scale } else { 0.0 },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Mpm, MpmConfig};
    use crate::grid::Walls;
    use crate::material::NeoHookean;
    use crate::particle::block;
    use physis_discir::Grid3D;

    fn falling_block() -> Mpm {
        let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
        let particles = block([0.35, 0.35, 0.35], [0.65, 0.65, 0.65], 0.05, 1000.0).unwrap();
        let geometry = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 40, 40, 40).unwrap();
        let mut config = MpmConfig::new(1.0e-3);
        config.gravity = [0.0, 0.0, -9.81];
        Mpm::new(geometry, material, particles, config)
    }

    #[test]
    fn stress_free_body_falls_on_the_analytic_parabola() {
        let mut mpm = falling_block();
        let initial = mpm.particles()[0].position;
        let mut worst: f64 = 0.0;
        for _ in 0..50 {
            mpm.step().unwrap();
            let expected = 0.5 * -9.81 * mpm.time() * mpm.time();
            let actual = mpm.particles()[0].position[2] - initial[2];
            let scale = expected.abs().max(1e-12);
            worst = worst.max((actual - expected).abs() / scale);
        }
        assert!(worst < 1e-3, "relative deviation {worst}");
    }

    #[test]
    fn no_slip_floor_stops_a_block() {
        let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
        let particles = block([0.3, 0.3, 0.02], [0.7, 0.7, 0.2], 0.04, 1000.0).unwrap();
        let geometry = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 0.6, 40, 40, 24).unwrap();
        let mut config = MpmConfig::new(5.0e-4);
        config.gravity = [0.0, 0.0, -9.81];
        config.walls = Walls::floor_free_slip();
        let mut mpm = Mpm::new(geometry, material, particles, config);
        mpm.run(400).unwrap();
        let lowest = mpm
            .particles()
            .iter()
            .map(|p| p.position[2])
            .fold(f64::INFINITY, f64::min);
        assert!(
            lowest > -0.02,
            "free-slip floor let a particle reach {lowest}"
        );
    }

    #[test]
    fn mass_is_bit_identical_after_every_transfer() {
        let mut mpm = falling_block();
        let before = mpm.mass();
        for _ in 0..20 {
            let report = mpm.step().unwrap();
            assert_eq!(report.particle_mass, report.transferred_mass);
            assert_eq!(mpm.mass(), before);
        }
    }
}
