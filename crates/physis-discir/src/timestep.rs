//! CFL control and two-level local time stepping.
//!
//! [`CflControl`] turns the local wave and diffusion speeds into a stable `dt`.
//! The CFL number of a cell is
//!
//! ```text
//! CFL = dt * ( |u_x,east| + |u_x,west| ) / dx
//!          + dt * ( |u_y,north| + |u_y,south| ) / dy
//!          + 2 * alpha * dt * (1/dx² + 1/dy²)
//! ```
//!
//! The first two terms are the upwind advection limit, the third the explicit
//! diffusion limit. A step is stable when every cell has `CFL <= max_courant`.
//!
//! [`Scalar2D::advance_local`] implements the blueprint's time-step buckets
//! reduced to two levels. Cells whose CFL at the coarse step is below
//! `substep_threshold` advance once with the coarse step; every other cell
//! advances twice with the half step. Faces that touch a coarse cell carry the
//! time-averaged flux of the two fine stages, so the flux buffer is synchronised
//! at the coarse boundary and no scalar or energy is created at the
//! fine/coarse interface.
//!
//! Both buckets are forward-Euler steps, which second-order upwind advection
//! amplifies. With [`TimeScheme::Heun`] a moving fluid therefore takes one Heun
//! step in every cell. That costs the same two flux evaluations.

use crate::field::Scalar2D;
use crate::flux::{
    AdvectionDiffusion, FaceFluxes, StepError, TimeScheme, divergence_of, face_fluxes,
};
use crate::grid::Grid2D;

/// Builds a stable `dt` from the local velocity and diffusivity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CflControl {
    /// Largest admissible local CFL number.
    pub max_courant: f64,
    /// Cells below this CFL number at the coarse step use the coarse bucket.
    pub substep_threshold: f64,
}

impl CflControl {
    /// Default CFL control with `max_courant = 0.5` and a 0.25 sub-stepping
    /// threshold.
    pub fn new(max_courant: f64) -> Self {
        let max_courant = if max_courant.is_finite() && max_courant > 0.0 {
            max_courant.min(1.0)
        } else {
            0.5
        };
        Self {
            max_courant,
            substep_threshold: 0.5 * max_courant,
        }
    }

    /// Overrides the sub-stepping threshold, clamped into `(0, max_courant]`.
    pub fn with_substep_threshold(mut self, threshold: f64) -> Self {
        let fallback = 0.5 * self.max_courant;
        self.substep_threshold = if threshold.is_finite() && threshold > 0.0 {
            threshold.min(self.max_courant)
        } else {
            fallback
        };
        self
    }

    /// Per-cell CFL number for a step of `dt`.
    ///
    /// The diffusive part uses the cell's own diffusivity, although a face next
    /// to a better conductor carries up to twice the cell's conductivity. It is
    /// still a bound: `k_f (a - b)^2 <= 2 (k_a a^2 + k_b b^2)` for the harmonic
    /// mean `k_f`, so the capacity-weighted norm cannot grow while this number
    /// is at most one. Above one half it can overshoot next to such a face.
    pub fn local_cfl(&self, model: &AdvectionDiffusion, dt: f64) -> Scalar2D {
        let grid = model.diffusivity.grid().clone();
        let dx = grid.dx();
        let dy = grid.dy();
        let mut cfl = Scalar2D::cell(grid.clone());
        let mut velocity = model.velocity.clone();
        velocity.apply_boundary();
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let speed = (velocity.x_at(i as isize, j as isize).abs()
                    + velocity.x_at(i as isize + 1, j as isize).abs())
                    / dx
                    + (velocity.y_at(i as isize, j as isize).abs()
                        + velocity.y_at(i as isize, j as isize + 1).abs())
                        / dy;
                let alpha = model.diffusivity.value(i as isize, j as isize);
                let diffusive = 2.0 * alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy));
                cfl.set(i, j, [(speed + diffusive) * dt]);
            }
        }
        cfl
    }

    /// Largest stable step, or `None` when the domain is at rest and has no
    /// diffusivity (no limit).
    pub fn stable_dt(&self, model: &AdvectionDiffusion) -> Option<f64> {
        let rate = self.local_cfl(model, 1.0).max_abs();
        if rate > 0.0 {
            Some(self.max_courant / rate)
        } else {
            None
        }
    }

    /// Largest stable step including a uniform acceleration bound, such as a
    /// body force or buoyancy, in m/s².
    ///
    /// The velocity limit alone sees only the start-of-step speed. A step of
    /// length `dt` also changes the speed by `a dt`, so the end-of-step CFL
    /// `2 (|v| + a dt) dt / h <= max_courant` gives the quadratic bound
    /// `a dt² + |v| dt - max_courant h / 2 <= 0`, the same bound the runtime's
    /// coupled clamp uses. `h` is the smallest cell size and `|v|` is the
    /// largest face speed. A non-positive or non-finite acceleration leaves the
    /// velocity-and-diffusion limit unchanged; a positive acceleration always
    /// yields a finite limit, even for a fluid at rest.
    pub fn stable_dt_with_acceleration(
        &self,
        model: &AdvectionDiffusion,
        acceleration: f64,
    ) -> Option<f64> {
        let base = self.stable_dt(model);
        if !acceleration.is_finite() || acceleration <= 0.0 {
            return base;
        }
        let grid = model.diffusivity.grid();
        let cell = grid.dx().min(grid.dy());
        let mut velocity = model.velocity.clone();
        velocity.apply_boundary();
        let speed = velocity.max_speed();
        let budget = 2.0 * acceleration * self.max_courant * cell;
        // The root in the form that does not subtract: `-speed + sqrt(..)` cancels
        // to zero when the acceleration is tiny beside the speed.
        let accelerated = self.max_courant * cell / (speed + (speed * speed + budget).sqrt());
        Some(match base {
            Some(limit) => limit.min(accelerated),
            None => accelerated,
        })
    }

    /// Clamps a requested step to the stability limit.
    ///
    /// # Errors
    ///
    /// Returns [`StepError`] for an invalid request or when no positive
    /// step can satisfy the stability limit.
    pub fn clamp_dt(&self, requested: f64, model: &AdvectionDiffusion) -> Result<f64, StepError> {
        if !requested.is_finite() {
            return Err(StepError::NonFiniteDt);
        }
        if requested <= 0.0 {
            return Err(StepError::NonPositiveDt);
        }
        Ok(match self.stable_dt(model) {
            Some(limit) if limit <= 0.0 => {
                return Err(StepError::InvalidProperty("no positive stable time step"));
            }
            Some(limit) => requested.min(limit),
            None => requested,
        })
    }

    /// Clamps a requested step to the velocity, diffusion and acceleration
    /// stability limit (see [`Self::stable_dt_with_acceleration`]).
    ///
    /// # Errors
    ///
    /// Returns [`StepError`] for an invalid request or when no positive
    /// step can satisfy the stability limit.
    pub fn clamp_dt_with_acceleration(
        &self,
        requested: f64,
        model: &AdvectionDiffusion,
        acceleration: f64,
    ) -> Result<f64, StepError> {
        if !requested.is_finite() {
            return Err(StepError::NonFiniteDt);
        }
        if requested <= 0.0 {
            return Err(StepError::NonPositiveDt);
        }
        Ok(
            match self.stable_dt_with_acceleration(model, acceleration) {
                Some(limit) if limit <= 0.0 => {
                    return Err(StepError::InvalidProperty("no positive stable time step"));
                }
                Some(limit) => requested.min(limit),
                None => requested,
            },
        )
    }
}

impl Default for CflControl {
    fn default() -> Self {
        Self::new(0.5)
    }
}

/// Outcome of a two-level local step.
#[derive(Clone, Debug)]
pub struct LocalAdvance {
    /// State after the coarse step.
    pub state: Scalar2D,
    /// Flux buffer over the coarse step: fine cells see the two sub-step fluxes
    /// individually, and any face touching a coarse cell carries their average.
    pub fluxes: FaceFluxes,
    /// Coarse step length; the fine step is half of it.
    pub coarse_dt: f64,
    /// Half step length used by the fine bucket.
    pub fine_dt: f64,
    /// Cells that advanced twice.
    pub fine_cells: usize,
    /// Cells that advanced once.
    pub coarse_cells: usize,
    /// Largest local CFL number at the coarse step.
    pub max_courant: f64,
}

impl Scalar2D {
    /// Advances the field with two-level local time stepping.
    ///
    /// The split update takes forward-Euler substeps. It is used when some
    /// cell is in the fine bucket and the fluid is at rest or `model.time` is
    /// [`TimeScheme::Euler`]. Otherwise every cell is coarse and takes one
    /// [`Scalar2D::advance`] step, which honours `model.time`.
    ///
    /// # Errors
    ///
    /// Returns [`StepError`] for invalid `dt_requested` or a model that does
    /// not match the state's grid.
    pub fn advance_local(
        &self,
        model: &AdvectionDiffusion,
        cfl: &CflControl,
        dt_requested: f64,
    ) -> Result<LocalAdvance, StepError> {
        model.validate(self)?;
        let coarse_dt = cfl.clamp_dt(dt_requested, model)?;
        let fine_dt = 0.5 * coarse_dt;
        let grid = self.grid().clone();
        let local = cfl.local_cfl(model, coarse_dt);
        let split = model.time == TimeScheme::Euler || model.velocity.max_speed() == 0.0;
        let mut fine = vec![false; grid.cell_count()];
        for (i, j) in grid.iter_cells() {
            fine[grid.flat_index(i, j)] =
                split && local.value(i as isize, j as isize) >= cfl.substep_threshold;
        }
        let fine_cells = fine.iter().filter(|is_fine| **is_fine).count();
        let coarse_cells = grid.cell_count() - fine_cells;
        let max_courant = local.max_abs();

        if fine_cells == 0 {
            let step = self.advance(model, coarse_dt)?;
            return Ok(LocalAdvance {
                state: step.state,
                fluxes: step.fluxes,
                coarse_dt,
                fine_dt,
                fine_cells,
                coarse_cells,
                max_courant,
            });
        }

        let first = face_fluxes(self, model);
        let after_first = update_masked(self, &first, model, fine_dt, &fine, &grid);
        let second = face_fluxes(&after_first, model);
        let after_second = update_masked(&after_first, &second, model, fine_dt, &fine, &grid);

        let mut coarse = vec![false; grid.cell_count()];
        for (index, is_coarse) in coarse.iter_mut().enumerate() {
            *is_coarse = !fine[index];
        }
        let averaged = first.averaged(&second);
        let advanced = update_masked(self, &averaged, model, coarse_dt, &coarse, &grid);

        let mut out = after_second;
        for (i, j) in grid.iter_cells() {
            if coarse[grid.flat_index(i, j)] {
                out.set(i, j, advanced.get(i as isize, j as isize));
            }
        }
        out.set_bounds(self.bounds());

        Ok(LocalAdvance {
            state: out,
            fluxes: averaged,
            coarse_dt,
            fine_dt,
            fine_cells,
            coarse_cells,
            max_courant,
        })
    }
}

fn update_masked(
    base: &Scalar2D,
    fluxes: &FaceFluxes,
    model: &AdvectionDiffusion,
    dt: f64,
    include: &[bool],
    grid: &Grid2D,
) -> Scalar2D {
    let mut out = base.clone();
    for (i, j) in grid.iter_cells() {
        if include[grid.flat_index(i, j)] {
            let rate = divergence_of(fluxes, grid, i, j);
            let capacity = model.capacity.value(i as isize, j as isize);
            let value = base.value(i as isize, j as isize) - dt * rate / capacity;
            out.set(i, j, [value]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::CflControl;
    use crate::field::Scalar2D;
    use crate::flux::{AdvectionDiffusion, TimeScheme};
    use crate::grid::{Bounds, Grid2D, Location};

    #[test]
    fn default_is_half() {
        assert_eq!(CflControl::default().max_courant, 0.5);
        assert_eq!(CflControl::new(f64::NAN).max_courant, 0.5);
        assert_eq!(CflControl::new(4.0).max_courant, 1.0);
    }

    #[test]
    fn stable_dt_binds_the_diffusion_limit() {
        let grid = Grid2D::square(1.0, 50).unwrap();
        let model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 1.0e-3);
        let control = CflControl::new(0.5);
        let limit = control.stable_dt(&model).unwrap();
        let dx = grid.dx();
        let expected = 0.5 / (2.0 * 1.0e-3 * 2.0 / (dx * dx));
        assert!((limit - expected).abs() < 1e-12 * expected);
    }

    #[test]
    fn a_tiny_acceleration_leaves_the_velocity_limit() {
        let grid = Grid2D::square(1.0, 32).unwrap();
        let model = AdvectionDiffusion::uniform(&grid, [0.7, 0.0], 0.0);
        let control = CflControl::new(0.5);
        let still = control.stable_dt(&model).unwrap();
        for acceleration in [1.0e-300, 1.0e-20, 1.0e-16, 1.0e-12] {
            let limit = control
                .stable_dt_with_acceleration(&model, acceleration)
                .unwrap();
            assert!(
                (limit - still).abs() < 1e-9 * still,
                "acceleration {acceleration:e} gave {limit:e}, not {still:e}"
            );
        }
    }

    #[test]
    fn diffusion_at_the_limit_never_grows_across_material_contrast() {
        let grid = Grid2D::square(1.0, 16).unwrap();
        let mut seed = 7_u64;
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1_u64 << 31) as f64
        };
        for spread in [0.0, 2.0, 5.0] {
            let mut alpha = Scalar2D::cell(grid.clone());
            let mut capacity = Scalar2D::cell(grid.clone());
            let mut state = Scalar2D::cell(grid.clone());
            for (i, j) in grid.iter_cells() {
                alpha.set_value(i, j, 10_f64.powf(spread * (random() - 1.0)));
                capacity.set_value(i, j, 10_f64.powf(spread * random()));
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                state.set_value(i, j, sign * random());
            }
            state.set_bounds(Bounds::dirichlet(0.0));
            let mut model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 1.0)
                .with_time(TimeScheme::Euler)
                .with_bounds(Bounds::dirichlet(0.0));
            model.diffusivity = alpha;
            model.capacity = capacity.clone();
            let dt = CflControl::new(1.0).stable_dt(&model).unwrap();
            let norm = |field: &Scalar2D| -> f64 {
                grid.iter_cells()
                    .map(|(i, j)| (i as isize, j as isize))
                    .map(|(i, j)| capacity.value(i, j) * field.value(i, j).powi(2))
                    .sum()
            };
            let mut before = norm(&state);
            for step in 0..200 {
                state = state.advance(&model, dt).unwrap().state;
                let after = norm(&state);
                assert!(
                    after <= before * (1.0 + 1e-12),
                    "spread {spread}: step {step} grew from {before:e} to {after:e}"
                );
                before = after;
            }
        }
    }

    #[test]
    fn still_fluid_has_no_limit() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 0.0);
        assert!(CflControl::default().stable_dt(&model).is_none());
    }

    #[test]
    fn local_cfl_matches_the_formula() {
        let grid = Grid2D::square(1.0, 10).unwrap();
        let model = AdvectionDiffusion::uniform(&grid, [0.3, 0.4], 0.0);
        let control = CflControl::new(0.5);
        let dt = 0.01;
        let cfl = control.local_cfl(&model, dt);
        let expected = dt * (2.0 * 0.3 / grid.dx() + 2.0 * 0.4 / grid.dy());
        assert!((cfl.value(3, 3) - expected).abs() < 1e-12);
    }

    #[test]
    fn substep_threshold_is_clamped_and_switches_the_local_bucket() {
        let control = CflControl::new(0.5);
        assert_eq!(control.substep_threshold, 0.25);
        assert_eq!(control.with_substep_threshold(0.9).substep_threshold, 0.5);
        assert_eq!(control.with_substep_threshold(0.1).substep_threshold, 0.1);
        for invalid in [0.0, -0.2, f64::NAN, f64::INFINITY] {
            assert_eq!(
                control.with_substep_threshold(invalid).substep_threshold,
                0.25,
                "invalid threshold {invalid} must fall back to half the CFL budget"
            );
        }

        // A uniform current gives every cell the same CFL (about 0.16 at
        // dt = 0.01, dx = 1/8), so the threshold alone decides the bucket split.
        let grid = Grid2D::square(1.0, 8).unwrap();
        let model = AdvectionDiffusion::uniform(&grid, [1.0, 0.0], 0.0)
            .with_bounds(Bounds::periodic())
            .with_time(TimeScheme::Euler);
        let mut field = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        field.set_bounds(Bounds::periodic());
        let dt = 0.01;
        let cfl = control.local_cfl(&model, dt).max_abs();
        assert!(cfl > 0.1 && cfl < 0.25, "unexpected CFL {cfl}");

        let coarse = field.advance_local(&model, &control, dt).unwrap();
        assert_eq!(coarse.fine_cells, 0);
        assert_eq!(coarse.coarse_cells, grid.cell_count());

        let eager = control.with_substep_threshold(0.1);
        let fine = field.advance_local(&model, &eager, dt).unwrap();
        assert_eq!(fine.fine_cells, grid.cell_count());
        assert_eq!(fine.coarse_cells, 0);
    }

    #[test]
    fn local_step_conserves_and_stays_stable() {
        let grid = Grid2D::square(1.0, 40).unwrap();
        let mut velocity = crate::field::FaceVector2D::zero(&grid);
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let speed = if i < grid.nx() / 2 { 2.0 } else { 0.01 };
                velocity.x.set(i, j, [speed]);
                velocity.x.set(i + 1, j, [speed]);
            }
        }
        let mut model = AdvectionDiffusion::from_fields(
            velocity,
            Scalar2D::constant(grid.clone(), Location::Cell, 1.0e-5),
        )
        .with_time(TimeScheme::Euler);
        model.velocity.set_bounds(Bounds::neumann());
        let control = CflControl::new(0.5);
        let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
            (-((x - 0.35) * (x - 0.35) + (y - 0.5) * (y - 0.5)) / 0.01).exp()
        });
        field.set_bounds(Bounds::neumann());
        let mut state = field;
        let mut ledger = crate::conservation::ConservationLedger::new();
        ledger.begin_scalar(&state);
        let mut max_cfl: f64 = 0.0;
        for _ in 0..5 {
            let step = state.advance_local(&model, &control, 0.01).unwrap();
            assert!(step.fine_cells > 0 && step.coarse_cells > 0);
            max_cfl = max_cfl.max(step.max_courant);
            ledger.account_flux(&step.fluxes, step.coarse_dt);
            state = step.state;
        }
        assert!(max_cfl <= control.max_courant + 1e-12);
        let report = ledger.finish(Some(&state), None);
        assert!(report.mass_drift_relative() < 1e-12, "{report}");
    }
}
