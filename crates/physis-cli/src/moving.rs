//! Rigid motion and conservative heat transport on a fixed Eulerian grid.
//!
//! A binary raster of a rigid body can gain or lose cells without a physical
//! change of volume. Each phase keeps its initial represented volume, shared
//! equally among its current cells. This fixes the integral of heat capacity
//! and lets a constant temperature remain constant even at a count change.

use physis_discir::flow::{FlowBounds, project_velocity};
use physis_discir::flow3d::{Flow3DBody, Flow3DBodyStep, IncompressibleFlow3D};
use physis_discir::{
    AdvectionDiffusion3D, CflControl3D, FaceVector2D, FaceVector3D, HeatCapacity, HeatCapacity3D,
    KahanSum, Region, Region3D, Scalar2D, Scalar3D,
};

use crate::lower::{FlowThermal3DConfig, FlowThermalConfig};

/// Buoyancy depends on deviation from the reference temperature. Both a
/// cold region and a hot region can set the limiting acceleration.
pub(crate) fn buoyancy_limit_3d(config: &FlowThermal3DConfig) -> f64 {
    let Some(buoyancy) = config.buoyancy else {
        return 0.;
    };
    let extreme = config
        .grid
        .iter_cells()
        .map(|(i, j, k)| config.temperature.value(i as isize, j as isize, k as isize))
        .fold(buoyancy.t_ref, |best, t| {
            if (t - buoyancy.t_ref).abs() > (best - buoyancy.t_ref).abs() {
                t
            } else {
                best
            }
        });
    let [x, y, z] = buoyancy.acceleration(extreme);
    x.hypot(y).hypot(z)
}

pub(super) fn buoyancy_limit_2d(config: &FlowThermalConfig) -> f64 {
    let Some(buoyancy) = config.buoyancy else {
        return 0.;
    };
    let extreme = config
        .grid
        .iter_cells()
        .map(|(i, j)| config.temperature.value(i as isize, j as isize))
        .fold(buoyancy.t_ref, |best, t| {
            if (t - buoyancy.t_ref).abs() > (best - buoyancy.t_ref).abs() {
                t
            } else {
                best
            }
        });
    let [x, y] = buoyancy.acceleration(extreme);
    x.hypot(y)
}

/// Upper bound using net gravity before the step-dependent drag is known.
/// Rationalizing the positive quadratic root also covers zero acceleration.
pub(super) fn body_dt<const D: usize>(
    velocity: [f64; D],
    gravity: [f64; D],
    density: f64,
    fluid_density: f64,
    budget: f64,
    requested: f64,
) -> f64 {
    let speed = velocity.into_iter().fold(0.0_f64, f64::hypot);
    let acceleration =
        gravity.into_iter().fold(0.0_f64, f64::hypot) * ((density - fluid_density) / density).abs();
    let denominator = speed + speed.hypot((2.0 * acceleration * budget).sqrt());
    if denominator == 0.0 {
        requested
    } else {
        requested.min(2.0 * budget / denominator)
    }
}

/// Trial updates include the actual drag. Commit only an admissible step,
/// before advancing the temperature, GPU projection, or any flux ledger.
pub(crate) fn advance_body_3d(
    coupled: &mut Flow3DBody,
    cfl: &CflControl3D,
    temperature: &Scalar3D,
    cell: f64,
    requested: f64,
) -> Result<Flow3DBodyStep, String> {
    let body = coupled.body();
    let budget = cfl.max_courant * cell;
    let mut dt = body_dt(
        body.velocity,
        body.gravity,
        body.density,
        body.fluid_density,
        budget,
        requested,
    );
    loop {
        let mut trial = coupled.clone();
        let step = trial
            .step(cfl, dt, Some(temperature))
            .map_err(|error| format!("flow step failed: {error}"))?;
        if step.body.displacement <= budget {
            *coupled = trial;
            return Ok(step);
        }
        dt = 0.5 * step.flow.dt;
    }
}

/// Remove the velocity of swept volume (handled by remapping) from the
/// heat flux, including at rotating faces. Project the masked velocity so
/// closing the interface cannot create a local source of temperature.
pub(super) fn relative_velocity(
    velocity: &FaceVector2D,
    region: &Region,
    temperature: &Scalar2D,
) -> Result<FaceVector2D, String> {
    let grid = temperature.grid();
    let first = temperature.value(0, 0);
    if grid
        .iter_cells()
        .all(|(i, j)| temperature.value(i as isize, j as isize) == first)
    {
        return Ok(FaceVector2D::zero(grid));
    }
    let mut velocity = velocity.clone();
    for (i, j) in region.cells() {
        velocity.x.set_value(i, j, 0.0);
        velocity.x.set_value(i + 1, j, 0.0);
        velocity.y.set_value(i, j, 0.0);
        velocity.y.set_value(i, j + 1, 0.0);
    }
    let tolerance = 1e-12;
    let projected = project_velocity(
        &velocity,
        1.0,
        FlowBounds::no_slip(),
        Some(region),
        tolerance,
        25_000,
        None,
    )
    .map_err(|error| format!("thermal velocity projection failed: {error}"))?;
    if !projected.residual.is_finite() || projected.residual > tolerance {
        return Err(format!(
            "thermal velocity projection left residual {}",
            projected.residual
        ));
    }
    Ok(projected.velocity)
}

pub(crate) fn thermal_model_3d(
    flow: &IncompressibleFlow3D,
    region: &Region3D,
    temperature: &Scalar3D,
    capacity: &HeatCapacity3D,
    diffusivity: &Scalar3D,
) -> Result<AdvectionDiffusion3D, String> {
    let mut model = flow.thermal_model(capacity.field(), diffusivity);
    let grid = temperature.grid();
    let first = temperature.value(0, 0, 0);
    model.velocity = if grid
        .iter_cells()
        .all(|(i, j, k)| temperature.value(i as isize, j as isize, k as isize) == first)
    {
        FaceVector3D::zero(grid)
    } else {
        flow.relative_thermal_velocity(region)
            .map_err(|error| format!("thermal velocity projection failed: {error}"))?
    };
    Ok(model)
}

/// A pressure update can increase the velocity during the momentum step.
/// Subcycle heat over the full accepted interval on both backends.
pub(crate) fn thermal_steps(dt: f64, limit: Option<f64>) -> Result<u32, String> {
    let steps = (dt / limit.unwrap_or(f64::INFINITY)).ceil().max(1.0);
    if steps > u32::MAX as f64 {
        return Err("thermal subcycling exceeds the supported step count".to_owned());
    }
    Ok(steps as u32)
}

#[derive(Clone, Copy, Default)]
struct Phase {
    old: usize,
    new: usize,
    lost: usize,
    sum: KahanSum,
    displaced: KahanSum,
}

impl Phase {
    // A cell retained by this phase keeps as much of its previous volume
    // as possible. Pool the displaced material, sharing it among newly
    // occupied cells and the extra volume of retained cells. If the phase
    // grows in cell count, all old cells contribute their surplus volume.
    fn transfer(self) -> Result<(f64, f64), String> {
        if self.old == 0 || self.new == 0 {
            return Err("a moving mask must retain both solid and fluid cells".to_owned());
        }
        let retained = (self.new as f64 / self.old as f64).min(1.0);
        let surplus = self.new.saturating_sub(self.old);
        let donors = self.lost + surplus;
        let mean = if donors > 0 {
            (self.displaced.value() + surplus as f64 * (self.sum.value() / self.old as f64))
                / donors as f64
        } else {
            0.0
        };
        Ok((retained, mean))
    }
}

struct Transfer([(f64, f64); 2]);

impl Transfer {
    fn new(cells: impl Iterator<Item = (bool, bool, f64)>) -> Result<Self, String> {
        let mut phases = [Phase::default(); 2];
        for (old, new, temperature) in cells {
            phases[new as usize].new += 1;
            let phase = &mut phases[old as usize];
            phase.old += 1;
            phase.sum.add(temperature);
            if old != new {
                phase.lost += 1;
                phase.displaced.add(temperature);
            }
        }
        Ok(Self([phases[0].transfer()?, phases[1].transfer()?]))
    }

    fn apply(&self, old: bool, new: bool, temperature: f64) -> f64 {
        let (retained, mean) = self.0[new as usize];
        if old == new {
            temperature + (mean - temperature) * (1.0 - retained)
        } else {
            mean
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Remap {
    pub initial_solid: usize,
    pub solid: usize,
    total: usize,
    pub residual: KahanSum,
}

impl Remap {
    pub(crate) fn new(solid: usize, total: usize) -> Self {
        Self {
            initial_solid: solid,
            solid,
            total,
            residual: KahanSum::new(),
        }
    }

    pub(super) fn solid_weight(&self) -> f64 {
        self.initial_solid as f64 / self.solid as f64
    }

    pub(super) fn fluid_weight(&self) -> f64 {
        (self.total - self.initial_solid) as f64 / (self.total - self.solid) as f64
    }

    pub(super) fn move_2d(
        &mut self,
        config: &FlowThermalConfig,
        old: &Region,
        new: &Region,
        temperature: &mut Scalar2D,
        capacity: &mut HeatCapacity,
        diffusivity: &mut Scalar2D,
    ) -> Result<(), String> {
        let grid = &config.grid;
        let before = capacity.energy(temperature);
        let transfer = Transfer::new(grid.iter_cells().map(|(i, j)| {
            (
                old.contains(i, j),
                new.contains(i, j),
                temperature.value(i as isize, j as isize),
            )
        }))?;
        self.solid = new.count();
        capacity.assign_weighted(new, &config.solid_material, self.solid_weight());
        capacity.assign_weighted(
            &new.complement(),
            &config.fluid_material,
            self.fluid_weight(),
        );
        for (i, j) in grid.iter_cells() {
            let (ii, jj) = (i as isize, j as isize);
            let solid = new.contains(i, j);
            let value = transfer.apply(old.contains(i, j), solid, temperature.value(ii, jj));
            temperature.set_value(i, j, value);
            let material = if solid {
                &config.solid_material
            } else {
                &config.fluid_material
            };
            diffusivity.set_value(i, j, material.conductivity() / capacity.at(ii, jj));
        }
        temperature.apply_boundary();
        self.residual.add(capacity.energy(temperature) - before);
        Ok(())
    }

    pub(crate) fn move_3d(
        &mut self,
        config: &FlowThermal3DConfig,
        old: &Region3D,
        new: &Region3D,
        temperature: &mut Scalar3D,
        capacity: &mut HeatCapacity3D,
        diffusivity: &mut Scalar3D,
    ) -> Result<(), String> {
        let grid = &config.grid;
        let before = capacity.energy(temperature);
        let transfer = Transfer::new(grid.iter_cells().map(|(i, j, k)| {
            (
                old.contains(i, j, k),
                new.contains(i, j, k),
                temperature.value(i as isize, j as isize, k as isize),
            )
        }))?;
        self.solid = new.count();
        capacity.assign_weighted(new, &config.solid_material, self.solid_weight());
        capacity.assign_weighted(
            &new.complement(),
            &config.fluid_material,
            self.fluid_weight(),
        );
        for (i, j, k) in grid.iter_cells() {
            let (ii, jj, kk) = (i as isize, j as isize, k as isize);
            let solid = new.contains(i, j, k);
            let value = transfer.apply(old.contains(i, j, k), solid, temperature.value(ii, jj, kk));
            temperature.set_value(i, j, k, value);
            let material = if solid {
                &config.solid_material
            } else {
                &config.fluid_material
            };
            diffusivity.set_value(i, j, k, material.conductivity() / capacity.at(ii, jj, kk));
        }
        temperature.apply_boundary();
        self.residual.add(capacity.energy(temperature) - before);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Transfer;

    #[test]
    fn each_phase_preserves_its_mean_and_bounds_under_remapping() {
        let values = [300., 501., 525., 310., 320., 395.];
        let old = [false, true, true, false, false, false];
        for new in [
            [false, false, true, true, false, false],
            [true, false, true, true, true, false],
            [false, false, false, true, false, false],
        ] {
            let transfer =
                Transfer::new((0..values.len()).map(|i| (old[i], new[i], values[i]))).unwrap();
            for solid in [true, false] {
                let phase: Vec<_> = (0..values.len())
                    .filter(|&i| old[i] == solid)
                    .map(|i| values[i])
                    .collect();
                let low = phase.iter().copied().fold(f64::INFINITY, f64::min);
                let high = phase.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let remapped: Vec<_> = (0..values.len())
                    .filter(|&i| new[i] == solid)
                    .map(|i| transfer.apply(old[i], new[i], values[i]))
                    .collect();
                assert!(remapped.iter().all(|v| (low..=high).contains(v)));
                let mean = |temperatures: &[f64]| {
                    temperatures.iter().sum::<f64>() / temperatures.len() as f64
                };
                assert!((mean(&phase) - mean(&remapped)).abs() < 1e-12);
            }
        }
        assert!(Transfer::new(old.into_iter().map(|solid| (solid, false, 300.))).is_err());
    }
}
