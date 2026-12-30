//! Momentum accounting, in the spirit of the existing [`ConservationReport`].
//!
//! The total momentum of the staggered field is the face-weighted sum
//! `P = Σ ρ v · w` with `w = volume` on interior faces and half a volume on the
//! boundary faces, so it equals `Σ ρ v_cell volume` exactly. Every discrete
//! term of a step changes that sum by a bookkeeping impulse, and the residual
//!
//! ```text
//! residual = (P_final - P_initial) - Σ impulses - (inflow - outflow)
//! ```
//!
//! therefore isolates the truncation error of the scheme. The `pressure`
//! impulse includes the boundary pressure force the projection applies at an
//! outlet, and `inflow`/`outflow` are the signed momentum fluxes entering and
//! leaving through non-periodic boundary faces (with cross-velocity transport
//! and reversed flow handled with the same sign convention). In a closed or
//! periodic domain the net boundary momentum is zero; for open domains it is
//! an explicit term of the budget instead of being omitted.
//!
//! [`ConservationReport`]: crate::conservation::ConservationReport

use std::fmt;

use crate::field::Scalar2D;
use crate::grid::Grid2D;
use crate::kahan::KahanSum;

/// Per-step impulse carried by one discrete term, split into components.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowImpulse {
    /// Advective momentum impulse in kg·m/s.
    pub advective: [f64; 2],
    /// Viscous momentum impulse.
    pub viscous: [f64; 2],
    /// Pressure-gradient momentum impulse.
    pub pressure: [f64; 2],
    /// Body-force momentum impulse.
    pub body: [f64; 2],
    /// Buoyancy momentum impulse.
    pub buoyancy: [f64; 2],
    /// Brinkman drag momentum impulse.
    pub drag: [f64; 2],
}

/// Momentum totals before and after a run, with the impulse budget.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MomentumReport {
    /// Total momentum at the start.
    pub initial: [f64; 2],
    /// Total momentum at the end.
    pub final_momentum: [f64; 2],
    /// Momentum carried into the domain through the boundary.
    pub inflow: [f64; 2],
    /// Momentum carried out of the domain through the boundary.
    pub outflow: [f64; 2],
    /// Advective momentum impulse accumulated over the run.
    pub advective: [f64; 2],
    /// Viscous momentum impulse accumulated over the run.
    pub viscous: [f64; 2],
    /// Pressure-gradient impulse accumulated over the run.
    pub pressure: [f64; 2],
    /// Body-force impulse accumulated over the run.
    pub body: [f64; 2],
    /// Buoyancy impulse accumulated over the run.
    pub buoyancy: [f64; 2],
    /// Brinkman drag impulse accumulated over the run.
    pub drag: [f64; 2],
    /// `P_final - P_initial`.
    pub accumulated: [f64; 2],
    /// Unexplained momentum change (should be at round-off).
    pub residual: [f64; 2],
}

impl MomentumReport {
    /// Residual magnitude relative to the largest momentum or impulse scale.
    pub fn residual_relative(&self) -> f64 {
        let scale = magnitude(self.initial)
            .max(magnitude(self.final_momentum))
            .max(magnitude(self.inflow))
            .max(magnitude(self.outflow))
            .max(magnitude(self.pressure))
            .max(magnitude(self.advective))
            .max(magnitude(self.viscous))
            .max(magnitude(self.body))
            .max(magnitude(self.buoyancy))
            .max(magnitude(self.drag))
            .max(f64::MIN_POSITIVE);
        magnitude(self.residual) / scale
    }
}

impl fmt::Display for MomentumReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "momentum balance (x, y in kg·m/s)\n  initial   ({:>13.6e}, {:>13.6e})\n  final     ({:>13.6e}, {:>13.6e})",
            self.initial[0], self.initial[1], self.final_momentum[0], self.final_momentum[1]
        )?;
        writeln!(
            f,
            "  in        ({:>13.6e}, {:>13.6e})\n  out       ({:>13.6e}, {:>13.6e})\n  accum     ({:>13.6e}, {:>13.6e})",
            self.inflow[0],
            self.inflow[1],
            self.outflow[0],
            self.outflow[1],
            self.accumulated[0],
            self.accumulated[1]
        )?;
        writeln!(
            f,
            "  advect    ({:>13.6e}, {:>13.6e})\n  viscous   ({:>13.6e}, {:>13.6e})\n  pressure  ({:>13.6e}, {:>13.6e})",
            self.advective[0],
            self.advective[1],
            self.viscous[0],
            self.viscous[1],
            self.pressure[0],
            self.pressure[1]
        )?;
        writeln!(
            f,
            "  body      ({:>13.6e}, {:>13.6e})\n  buoyancy  ({:>13.6e}, {:>13.6e})\n  drag      ({:>13.6e}, {:>13.6e})",
            self.body[0],
            self.body[1],
            self.buoyancy[0],
            self.buoyancy[1],
            self.drag[0],
            self.drag[1]
        )?;
        write!(
            f,
            "  residual  ({:>13.6e}, {:>13.6e})  rel {:>9.2e}",
            self.residual[0],
            self.residual[1],
            self.residual_relative()
        )
    }
}

/// Accumulates the per-step impulse budget into a [`MomentumReport`].
#[derive(Clone, Debug, Default)]
pub struct MomentumBalance {
    initial: [f64; 2],
    inflow: [f64; 2],
    outflow: [f64; 2],
    impulse: FlowImpulse,
}

impl MomentumBalance {
    /// Starts a budget from the current total momentum.
    pub fn begin(initial: [f64; 2]) -> Self {
        Self {
            initial,
            ..Self::default()
        }
    }

    /// Adds one step's impulses and boundary amounts.
    pub fn account(&mut self, impulse: &FlowImpulse, inflow: [f64; 2], outflow: [f64; 2]) {
        add(&mut self.impulse.advective, &impulse.advective);
        add(&mut self.impulse.viscous, &impulse.viscous);
        add(&mut self.impulse.pressure, &impulse.pressure);
        add(&mut self.impulse.body, &impulse.body);
        add(&mut self.impulse.buoyancy, &impulse.buoyancy);
        add(&mut self.impulse.drag, &impulse.drag);
        add(&mut self.inflow, &inflow);
        add(&mut self.outflow, &outflow);
    }

    /// Closes the budget against the final total momentum.
    pub fn finish(&self, final_momentum: [f64; 2]) -> MomentumReport {
        let mut accumulated = [0.0; 2];
        for k in 0..2 {
            accumulated[k] = final_momentum[k] - self.initial[k];
        }
        let mut total = [0.0; 2];
        add(&mut total, &self.impulse.advective);
        add(&mut total, &self.impulse.viscous);
        add(&mut total, &self.impulse.pressure);
        add(&mut total, &self.impulse.body);
        add(&mut total, &self.impulse.buoyancy);
        add(&mut total, &self.impulse.drag);
        add(&mut total, &self.inflow);
        for (k, sum) in total.iter_mut().enumerate() {
            *sum -= self.outflow[k];
        }
        let mut residual = [0.0; 2];
        for k in 0..2 {
            residual[k] = accumulated[k] - total[k];
        }
        MomentumReport {
            initial: self.initial,
            final_momentum,
            inflow: self.inflow,
            outflow: self.outflow,
            advective: self.impulse.advective,
            viscous: self.impulse.viscous,
            pressure: self.impulse.pressure,
            body: self.impulse.body,
            buoyancy: self.impulse.buoyancy,
            drag: self.impulse.drag,
            accumulated,
            residual,
        }
    }
}

fn add(accumulator: &mut [f64; 2], value: &[f64; 2]) {
    for k in 0..2 {
        accumulator[k] += value[k];
    }
}

fn magnitude(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

/// Face-weighted sum `Σ w · value` along `x`, `w = volume` inside and half a
/// volume on the two boundary faces.
pub(crate) fn weighted_x(field: &Scalar2D, grid: &Grid2D) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let volume = grid.volume();
    let mut sum = KahanSum::new();
    for j in 0..ny {
        for i in 0..=nx {
            let weight = if i == 0 || i == nx { 0.5 } else { 1.0 };
            sum.add(weight * volume * field.value(i as isize, j as isize));
        }
    }
    sum.value()
}

/// Face-weighted sum `Σ w · value` along `y`.
pub(crate) fn weighted_y(field: &Scalar2D, grid: &Grid2D) -> f64 {
    let (nx, ny) = (grid.nx(), grid.ny());
    let volume = grid.volume();
    let mut sum = KahanSum::new();
    for j in 0..=ny {
        for i in 0..nx {
            let weight = if j == 0 || j == ny { 0.5 } else { 1.0 };
            sum.add(weight * volume * field.value(i as isize, j as isize));
        }
    }
    sum.value()
}

/// Total momentum vector `∫ ρ v dV` from the staggered face velocities.
pub(crate) fn momentum(u: &Scalar2D, v: &Scalar2D, grid: &Grid2D, density: f64) -> [f64; 2] {
    [density * weighted_x(u, grid), density * weighted_y(v, grid)]
}
