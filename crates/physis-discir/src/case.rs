//! The blueprint's example A as a Rust-built test case: a hot steel sphere in a
//! water tank, reduced to two dimensions.
//!
//! The constants mirror `examples/hot_sphere_2d.phys`: a 2 m × 2 m tank, a 5 cm
//! steel sphere centred at (1, 1) initially at 600 K, water at 293.15 K, and
//! five simulated seconds. Buoyancy is switched off for now (the gravity term
//! is omitted), so the velocity field stays zero and the sphere is stationary;
//! what remains is conjugate heat conduction between steel and water with a
//! per-cell heat capacity and conductivity.

use std::fmt;

use crate::conservation::{ConservationLedger, ConservationReport, HeatCapacity};
use crate::field::{FaceVector2D, Scalar2D};
use crate::flux::{AdvectionDiffusion, StepError};
use crate::grid::{Bounds, Grid2D, GridError, Location, Region};
use crate::material::Material;
use crate::timestep::CflControl;

/// Side length of the square tank in metres.
pub const TANK_EXTENT: f64 = 2.0;
/// Radius of the steel sphere in metres.
pub const SPHERE_RADIUS: f64 = 0.05;
/// Centre of the steel sphere in metres.
pub const SPHERE_CENTRE: [f64; 2] = [1.0, 1.0];
/// Initial sphere temperature in K.
pub const SPHERE_TEMPERATURE: f64 = 600.0;
/// Initial water temperature in K.
pub const WATER_TEMPERATURE: f64 = 293.15;
/// Simulated duration of the `ThermalDrop` solve block, in seconds.
pub const DURATION: f64 = 5.0;

/// Summary of a [`HotSphereCase`] run.
#[derive(Clone, Debug)]
pub struct RunReport {
    /// Number of time steps taken.
    pub steps: usize,
    /// Simulated time in seconds.
    pub simulated_time: f64,
    /// Largest local CFL number observed.
    pub max_courant: f64,
    /// Conservation accounting over the run.
    pub conservation: ConservationReport,
}

impl fmt::Display for RunReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "hot sphere: {} steps, {:.3} s, max CFL {:.3}",
            self.steps, self.simulated_time, self.max_courant
        )?;
        write!(f, "{}", self.conservation)
    }
}

/// A pre-built two-material thermal problem on a uniform grid.
#[derive(Clone, Debug)]
pub struct HotSphereCase {
    grid: Grid2D,
    sphere: Region,
    water: Material,
    steel: Material,
    temperature: Scalar2D,
    capacity: HeatCapacity,
    conductivity: Scalar2D,
    time: f64,
}

impl HotSphereCase {
    /// Builds the case with `nx * ny` cells.
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] for a degenerate grid.
    pub fn new(nx: usize, ny: usize) -> Result<Self, GridError> {
        let grid = Grid2D::new(0.0, 0.0, TANK_EXTENT, TANK_EXTENT, nx, ny)?;
        let sphere = Region::disk(&grid, SPHERE_CENTRE, SPHERE_RADIUS);
        let water = Material::water();
        let steel = Material::steel();

        let mut temperature = Scalar2D::constant(grid.clone(), Location::Cell, WATER_TEMPERATURE);
        for (i, j) in sphere.cells() {
            temperature.set_value(i, j, SPHERE_TEMPERATURE);
        }

        let mut capacity = HeatCapacity::zeroed(&grid);
        capacity.assign(&sphere, &steel);
        capacity.assign(&sphere.complement(), &water);

        let mut conductivity = Scalar2D::cell(grid.clone());
        for (i, j) in sphere.complement().cells() {
            conductivity.set_value(i, j, water.conductivity());
        }
        for (i, j) in sphere.cells() {
            conductivity.set_value(i, j, steel.conductivity());
        }

        Ok(Self {
            grid,
            sphere,
            water,
            steel,
            temperature,
            capacity,
            conductivity,
            time: 0.0,
        })
    }

    /// The reference grid: 2 m tank at 2 cm resolution.
    pub fn standard() -> Self {
        Self::new(100, 100).expect("the reference hot-sphere grid is valid")
    }

    /// The grid the case is discretised on.
    pub fn grid(&self) -> &Grid2D {
        &self.grid
    }

    /// Cells occupied by the steel sphere.
    pub fn sphere(&self) -> &Region {
        &self.sphere
    }

    /// Cells occupied by water.
    pub fn fluid(&self) -> Region {
        self.sphere.complement()
    }

    /// Water properties.
    pub fn water(&self) -> &Material {
        &self.water
    }

    /// Steel properties.
    pub fn steel(&self) -> &Material {
        &self.steel
    }

    /// Current temperature field.
    pub fn temperature(&self) -> &Scalar2D {
        &self.temperature
    }

    /// Per-cell volumetric heat capacity.
    pub fn heat_capacity(&self) -> &HeatCapacity {
        &self.capacity
    }

    /// Simulated time in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Per-cell thermal diffusivity `k / (rho cp)` in m²/s.
    pub fn diffusivity(&self) -> Scalar2D {
        let mut alpha = Scalar2D::cell(self.grid.clone());
        for (i, j) in self.grid.iter_cells() {
            let value = self.conductivity.value(i as isize, j as isize)
                / self.capacity.at(i as isize, j as isize);
            alpha.set_value(i, j, value);
        }
        alpha
    }

    /// Transport model: no velocity (buoyancy off), conduction only.
    pub fn model(&self) -> AdvectionDiffusion {
        let mut velocity = FaceVector2D::zero(&self.grid);
        velocity.set_bounds(Bounds::neumann());
        AdvectionDiffusion::from_fields(velocity, self.diffusivity())
            .with_capacity(self.capacity.field().clone())
            .with_bounds(Bounds::neumann())
    }

    /// Mean temperature over `region`.
    pub fn mean_temperature(&self, region: &Region) -> f64 {
        let count = region.count();
        if count == 0 {
            return f64::NAN;
        }
        let mut total = crate::kahan::KahanSum::new();
        for (i, j) in region.cells() {
            total.add(self.temperature.value(i as isize, j as isize));
        }
        total.value() / count as f64
    }

    /// Advances the case by one Step controlled by `cfl`.
    pub fn step(&mut self, cfl: &CflControl, dt_requested: f64) -> Result<f64, StepError> {
        let model = self.model();
        let dt = cfl.clamp_dt(dt_requested, &model)?;
        let step = self.temperature.advance(&model, dt)?;
        self.temperature = step.state;
        self.time += dt;
        Ok(dt)
    }

    /// Runs for `duration` seconds with steps capped at `dt_requested` and by
    /// the CFL limit, recording energy conservation.
    pub fn run(
        &mut self,
        duration: f64,
        cfl: &CflControl,
        dt_requested: f64,
    ) -> Result<RunReport, StepError> {
        let model = self.model();
        let mut ledger = ConservationLedger::new();
        ledger.begin_energy(&self.temperature, &self.capacity);
        let target = self.time + duration;
        let mut steps = 0;
        let mut max_courant: f64 = 0.0;
        while self.time < target - 1e-12 * duration.max(1.0) {
            let remaining = target - self.time;
            let dt = cfl.clamp_dt(dt_requested.min(remaining), &model)?;
            let step = self.temperature.advance(&model, dt)?;
            ledger.account_flux(&step.fluxes, dt);
            max_courant = max_courant.max(cfl.local_cfl(&model, dt).max_abs());
            self.temperature = step.state;
            self.time += dt;
            steps += 1;
        }
        let conservation = ledger.finish(None, Some((&self.temperature, &self.capacity)));
        Ok(RunReport {
            steps,
            simulated_time: self.time,
            max_courant,
            conservation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{HotSphereCase, SPHERE_TEMPERATURE, WATER_TEMPERATURE};
    use crate::timestep::CflControl;

    #[test]
    fn reference_case_matches_the_example_script() {
        let case = HotSphereCase::standard();
        assert!((case.grid().dx() - 0.02).abs() < 1e-15);
        assert_eq!(case.sphere().count(), 16);
        assert!((case.mean_temperature(case.sphere()) - SPHERE_TEMPERATURE).abs() < 1e-12);
        assert!((case.mean_temperature(&case.fluid()) - WATER_TEMPERATURE).abs() < 1e-10);
        let alpha = case.diffusivity();
        let (i, j) = case.sphere().cells().next().unwrap();
        assert!(
            (alpha.value(i as isize, j as isize) - case.steel().thermal_diffusivity()).abs()
                < 1e-18
        );
    }

    #[test]
    fn one_step_cools_the_sphere_and_warms_the_water() {
        let mut case = HotSphereCase::new(80, 80).unwrap();
        let sphere = case.sphere().clone();
        let hot = case.mean_temperature(&sphere);
        let cold = case.mean_temperature(&case.fluid());
        case.step(&CflControl::default(), 0.01).unwrap();
        assert!(case.mean_temperature(&sphere) < hot);
        assert!(case.mean_temperature(&case.fluid()) > cold);
    }
}
