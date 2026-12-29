//! Conservation accounting.
//!
//! A flux-form update can only change a conserved total through the domain
//! boundary. [`ConservationLedger`] records the initial totals, accumulates the
//! boundary amounts over every step, and reports
//!
//! ```text
//! drift = (final - initial) - (in - out)
//! ```
//!
//! Every sum uses [`KahanSum`], so the reported drift is a statement about the
//! scheme rather than about floating-point accumulation order. For a
//! temperature field the "energy" is `sum(rho * cp * T * volume)` with the
//! per-cell volumetric heat capacity of [`HeatCapacity`].

use std::fmt;

use crate::field::Scalar2D;
use crate::flux::FaceFluxes;
use crate::grid::{Grid2D, Region};
use crate::kahan::KahanSum;
use crate::material::Material;

/// Per-cell volumetric heat capacity, `rho * cp` in J/(m³·K).
#[derive(Clone, Debug, PartialEq)]
pub struct HeatCapacity {
    field: Scalar2D,
}

impl HeatCapacity {
    /// The same capacity in every cell.
    pub fn uniform(grid: &Grid2D, material: &Material) -> Self {
        let value = material.volumetric_heat_capacity();
        Self {
            field: Scalar2D::constant(grid.clone(), crate::grid::Location::Cell, value),
        }
    }

    /// Zero capacity everywhere; build piecewise materials with
    /// [`HeatCapacity::assign`].
    pub fn zeroed(grid: &Grid2D) -> Self {
        Self {
            field: Scalar2D::cell(grid.clone()),
        }
    }

    /// Assigns a material's capacity to every cell of `region`.
    pub fn assign(&mut self, region: &Region, material: &Material) {
        self.assign_weighted(region, material, 1.0);
    }

    /// Assigns a material with a per-cell volume weight. A moving mask may
    /// cover a different number of cells while representing a fixed volume.
    pub fn assign_weighted(&mut self, region: &Region, material: &Material, weight: f64) {
        let value = material.volumetric_heat_capacity() * weight;
        for (i, j) in region.cells() {
            self.field.set_value(i, j, value);
        }
    }

    /// Capacity of cell `(i, j)`.
    pub fn at(&self, i: isize, j: isize) -> f64 {
        self.field.value(i, j)
    }

    /// The underlying field, for building a transport model.
    pub fn field(&self) -> &Scalar2D {
        &self.field
    }

    /// Thermal energy `sum(rho cp T volume)`, summed with compensation.
    pub fn energy(&self, temperature: &Scalar2D) -> f64 {
        assert!(
            self.field.on_grid(temperature.grid()),
            "heat capacity and temperature live on different grids"
        );
        let grid = self.field.grid();
        let volume = grid.volume();
        let mut sum = KahanSum::new();
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let capacity = self.field.value(i as isize, j as isize);
                let value = temperature.value(i as isize, j as isize);
                sum.add(capacity * value * volume);
            }
        }
        sum.value()
    }
}

/// Running record of boundary amounts between an initial and a final state.
#[derive(Clone, Debug, Default)]
pub struct ConservationLedger {
    grid: Option<Grid2D>,
    mass_initial: f64,
    energy_initial: f64,
    track_mass: bool,
    track_energy: bool,
    mass_in: KahanSum,
    mass_out: KahanSum,
    energy_in: KahanSum,
    energy_out: KahanSum,
}

impl ConservationLedger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the scalar's total volume integral as the initial mass.
    pub fn begin_scalar(&mut self, scalar: &Scalar2D) {
        self.grid = Some(scalar.grid().clone());
        self.mass_initial = scalar.volume_integral();
        self.track_mass = true;
    }

    /// Records the temperature field's energy as the initial energy.
    pub fn begin_energy(&mut self, temperature: &Scalar2D, capacity: &HeatCapacity) {
        self.grid = Some(temperature.grid().clone());
        self.energy_initial = capacity.energy(temperature);
        self.track_energy = true;
    }

    /// Adds the amounts crossing the boundary over `dt`.
    ///
    /// The fluxes already carry the capacity, so the same boundary amounts feed
    /// whichever totals the ledger tracks.
    pub fn account_flux(&mut self, fluxes: &FaceFluxes, dt: f64) {
        if let Some(grid) = &self.grid {
            let balance = fluxes.boundary_balance(grid, dt);
            if self.track_mass {
                self.mass_in.add(balance.inflow);
                self.mass_out.add(balance.outflow);
            }
            if self.track_energy {
                self.energy_in.add(balance.inflow);
                self.energy_out.add(balance.outflow);
            }
        }
    }

    /// Closes the ledger and computes the drift of both tracked quantities.
    pub fn finish(
        &self,
        scalar: Option<&Scalar2D>,
        energy: Option<(&Scalar2D, &HeatCapacity)>,
    ) -> ConservationReport {
        let mass_final = match (self.track_mass, scalar) {
            (true, Some(scalar)) => scalar.volume_integral(),
            _ => 0.0,
        };
        let energy_final = match (self.track_energy, energy) {
            (true, Some((temperature, capacity))) => capacity.energy(temperature),
            _ => 0.0,
        };
        let (mass_in, mass_out) = (self.mass_in.value(), self.mass_out.value());
        let (energy_in, energy_out) = (self.energy_in.value(), self.energy_out.value());
        ConservationReport {
            mass_initial: if self.track_mass {
                self.mass_initial
            } else {
                0.0
            },
            mass_final,
            mass_in: if self.track_mass { mass_in } else { 0.0 },
            mass_out: if self.track_mass { mass_out } else { 0.0 },
            mass_drift: if self.track_mass {
                (mass_final - self.mass_initial) - (mass_in - mass_out)
            } else {
                0.0
            },
            energy_initial: if self.track_energy {
                self.energy_initial
            } else {
                0.0
            },
            energy_final,
            energy_in: if self.track_energy { energy_in } else { 0.0 },
            energy_out: if self.track_energy { energy_out } else { 0.0 },
            energy_drift: if self.track_energy {
                (energy_final - self.energy_initial) - (energy_in - energy_out)
            } else {
                0.0
            },
        }
    }
}

/// Conserved totals before and after a run, with boundary in/out amounts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservationReport {
    /// Scalar volume integral at the start.
    pub mass_initial: f64,
    /// Scalar volume integral at the end.
    pub mass_final: f64,
    /// Scalar amount that entered through the boundary.
    pub mass_in: f64,
    /// Scalar amount that left through the boundary.
    pub mass_out: f64,
    /// `(mass_final - mass_initial) - (mass_in - mass_out)`.
    pub mass_drift: f64,
    /// Thermal energy at the start.
    pub energy_initial: f64,
    /// Thermal energy at the end.
    pub energy_final: f64,
    /// Energy that entered through the boundary.
    pub energy_in: f64,
    /// Energy that left through the boundary.
    pub energy_out: f64,
    /// `(energy_final - energy_initial) - (energy_in - energy_out)`.
    pub energy_drift: f64,
}

impl ConservationReport {
    /// Drift relative to the larger of the initial total and the net boundary
    /// amount.
    pub fn mass_drift_relative(&self) -> f64 {
        relative(
            self.mass_drift,
            self.mass_initial,
            self.mass_in - self.mass_out,
        )
    }

    /// Energy drift relative to the larger of the initial energy and the net
    /// boundary amount.
    pub fn energy_drift_relative(&self) -> f64 {
        relative(
            self.energy_drift,
            self.energy_initial,
            self.energy_in - self.energy_out,
        )
    }

    fn mass_line(&self) -> String {
        format!(
            "mass    initial {:>14.9e}  final {:>14.9e}  in {:>12.4e}  out {:>12.4e}  drift {:>10.3e} (rel {:>9.2e})",
            self.mass_initial,
            self.mass_final,
            self.mass_in,
            self.mass_out,
            self.mass_drift,
            self.mass_drift_relative()
        )
    }

    fn energy_line(&self) -> String {
        format!(
            "energy  initial {:>14.9e}  final {:>14.9e}  in {:>12.4e}  out {:>12.4e}  drift {:>10.3e} (rel {:>9.2e})",
            self.energy_initial,
            self.energy_final,
            self.energy_in,
            self.energy_out,
            self.energy_drift,
            self.energy_drift_relative()
        )
    }
}

impl fmt::Display for ConservationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "conservation report\n  {}\n  {}",
            self.mass_line(),
            self.energy_line()
        )
    }
}

fn relative(drift: f64, initial: f64, net: f64) -> f64 {
    let scale = initial.abs().max(net.abs()).max(f64::MIN_POSITIVE);
    drift.abs() / scale
}

#[cfg(test)]
mod tests {
    use super::{ConservationLedger, HeatCapacity};
    use crate::field::Scalar2D;
    use crate::flux::{AdvectionDiffusion, face_fluxes};
    use crate::grid::{Bounds, Grid2D, Location};
    use crate::material::Material;

    #[test]
    fn heat_capacity_is_piecewise() {
        let grid = Grid2D::square(2.0, 20).unwrap();
        let ball = crate::grid::Region::disk(&grid, [1.0, 1.0], 0.1);
        let mut capacity = HeatCapacity::zeroed(&grid);
        capacity.assign(&ball, &Material::steel());
        capacity.assign(&ball.complement(), &Material::water());
        let (i, j) = ball.cells().next().unwrap();
        assert_eq!(capacity.at(i as isize, j as isize), 7850.0 * 490.0);
        assert_eq!(
            capacity.at(0, 0),
            Material::water().volumetric_heat_capacity()
        );
    }

    #[test]
    fn boundary_flux_bookkeeping_closes_the_balance() {
        let grid = Grid2D::square(1.0, 16).unwrap();
        let mut field = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        field.set_bounds(Bounds::dirichlet(0.0));
        let capacity = HeatCapacity::uniform(&grid, &Material::water());
        let mut model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 1.0e-3);
        model = model.with_capacity(capacity.field().clone());
        let dt = 0.001;
        // The boundary balance of a step must explain the state change exactly.
        let fluxes = face_fluxes(&field, &model);
        let before = capacity.energy(&field);
        let step = field.advance(&model, dt).unwrap();
        let after = capacity.energy(&step.state);
        let balance = step.fluxes.boundary_balance(&grid, dt);
        let explained = before - balance.outflow + balance.inflow;
        assert!((explained - after).abs() <= 1e-9 * before.abs());
        assert!(balance.outflow > 0.0);
        let _ = fluxes;
    }

    #[test]
    fn ledger_reports_zero_drift_for_a_closed_domain() {
        let grid = Grid2D::square(1.0, 16).unwrap();
        let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
            (-((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)) / 0.01).exp()
        });
        let model = AdvectionDiffusion::uniform(&grid, [0.2, 0.0], 1.0e-3);
        let mut ledger = ConservationLedger::new();
        ledger.begin_scalar(&field);
        let mut state = field;
        for _ in 0..10 {
            let step = state.advance(&model, 0.002).unwrap();
            ledger.account_flux(&step.fluxes, 0.002);
            state = step.state;
        }
        let report = ledger.finish(Some(&state), None);
        assert!(report.mass_drift_relative() < 1e-14);
        assert!(report.to_string().contains("drift"));
    }
}
