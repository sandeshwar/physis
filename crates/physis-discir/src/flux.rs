//! Flux assembly for advection–diffusion and the conservative update.
//!
//! One scalar transport equation is solved in flux form:
//!
//! ```text
//! capacity * dphi/dt + div(F) = 0,   F = capacity * u phi - k grad(phi)
//! ```
//!
//! with `k = capacity * alpha` the conductivity. `capacity` is the volumetric
//! heat capacity for a temperature field (so the conserved quantity is energy)
//! and `1` for a bare scalar (so the conserved quantity is the scalar's volume
//! integral). The face flux is therefore already in conservative units, the
//! update divides by the cell's capacity, and energy crossing a face is
//! `capacity * alpha * grad(phi)` with the conductivity harmonically averaged —
//! the same number on both sides of a material interface. Because every face
//! flux is computed once and applied with opposite sign to the two adjacent
//! cells, the interior sum telescopes exactly and the only change in the
//! conserved total is the flux through the domain boundary.
//!
//! The default time integrator is the two-stage Heun (SSP-RK2) method. It is
//! still a convex combination of forward Euler steps, so the scheme remains
//! conservative; [`Step::fluxes`] reports the time-averaged face flux that the
//! update actually applied.

use crate::field::{FaceVector2D, Scalar2D};
use crate::grid::{Bc, Grid2D, Location};
use crate::kahan::KahanSum;

/// Reconstruction used for the advective face value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdvectionScheme {
    /// First-order upwind: the value of the upstream cell.
    Upwind,
    /// Second-order upwind, `1.5 phi_upstream - 0.5 phi_far_upstream`.
    #[default]
    SecondOrderUpwind,
    /// Second-order upwind with a monotone (minmod) slope limiter.
    ///
    /// The face value is `phi_upstream + 0.5 * minmod(phi_upstream - phi_far,
    /// phi_down - phi_upstream)`. On a smooth monotone ramp the two
    /// differences agree and the value is the same second-order upwind
    /// reconstruction as [`AdvectionScheme::SecondOrderUpwind`]. Across a jump
    /// the two differences disagree in sign, the slope vanishes and the value
    /// falls back to first-order upwind, so the reconstructed value never
    /// leaves the range of the two cells the face separates. The scheme is
    /// therefore total-variation diminishing (TVD) and cannot create a new
    /// extremum.
    LimitedSecondOrderUpwind,
}

/// Time integration used by [`Scalar2D::advance`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimeScheme {
    /// One forward Euler stage: first order, most diffusive.
    Euler,
    /// Two-stage Heun: second order, flux-consistent.
    #[default]
    Heun,
}

/// Everything a scalar transport step needs besides the state.
#[derive(Clone, Debug, PartialEq)]
pub struct AdvectionDiffusion {
    /// Staggered velocity in m/s.
    pub velocity: FaceVector2D,
    /// Per-cell diffusivity in m²/s.
    pub diffusivity: Scalar2D,
    /// Per-cell capacity in J/(m³·K); `1` for a bare scalar.
    pub capacity: Scalar2D,
    /// Advective face reconstruction.
    pub scheme: AdvectionScheme,
    /// Time integrator.
    pub time: TimeScheme,
}

impl AdvectionDiffusion {
    /// Uniform advection–diffusion on `grid`.
    pub fn uniform(grid: &Grid2D, velocity: [f64; 2], diffusivity: f64) -> Self {
        let mut speed = FaceVector2D::uniform(grid, velocity);
        speed.set_bounds(crate::grid::Bounds::default());
        Self {
            velocity: speed,
            diffusivity: Scalar2D::constant(grid.clone(), crate::grid::Location::Cell, diffusivity),
            capacity: Scalar2D::constant(grid.clone(), crate::grid::Location::Cell, 1.0),
            scheme: AdvectionScheme::default(),
            time: TimeScheme::default(),
        }
    }

    /// Uniform flow through a single material.
    ///
    /// The diffusivity is `k / (rho cp)` and the capacity `rho cp`, so the
    /// update conserves thermal energy `sum(rho cp T volume)`.
    pub fn for_material(
        grid: &Grid2D,
        velocity: [f64; 2],
        material: &crate::material::Material,
    ) -> Self {
        let mut model = Self::uniform(grid, velocity, material.thermal_diffusivity());
        model.capacity = Scalar2D::constant(
            grid.clone(),
            crate::grid::Location::Cell,
            material.volumetric_heat_capacity(),
        );
        model
    }

    /// Builds a model from a velocity and a diffusivity field, capacity `1`.
    pub fn from_fields(velocity: FaceVector2D, diffusivity: Scalar2D) -> Self {
        let capacity = Scalar2D::constant(diffusivity.grid().clone(), diffusivity.location(), 1.0);
        Self {
            velocity,
            diffusivity,
            capacity,
            scheme: AdvectionScheme::default(),
            time: TimeScheme::default(),
        }
    }

    /// Replaces the per-cell capacity (for example with volumetric heat capacity).
    pub fn with_capacity(mut self, capacity: Scalar2D) -> Self {
        self.capacity = capacity;
        self
    }

    /// Selects the advective reconstruction.
    pub fn with_scheme(mut self, scheme: AdvectionScheme) -> Self {
        self.scheme = scheme;
        self
    }

    /// Selects the time integrator.
    pub fn with_time(mut self, time: TimeScheme) -> Self {
        self.time = time;
        self
    }

    /// Applies the same boundary conditions to the velocity and both cell
    /// coefficient fields.
    pub fn with_bounds(mut self, bounds: crate::grid::Bounds) -> Self {
        self.velocity.set_bounds(bounds);
        self.diffusivity.set_bounds(bounds);
        self.capacity.set_bounds(bounds);
        self
    }

    /// Checks that every field belongs to `state`'s grid and that the
    /// coefficients are usable, without touching the state.
    pub fn validate(&self, state: &Scalar2D) -> Result<(), StepError> {
        let grid = state.grid();
        if !self.velocity.x.on_grid(grid)
            || !self.velocity.y.on_grid(grid)
            || !self.diffusivity.on_grid(grid)
            || !self.capacity.on_grid(grid)
        {
            return Err(StepError::GridMismatch);
        }
        if state.location() != Location::Cell
            || self.capacity.location() != Location::Cell
            || self.diffusivity.location() != Location::Cell
            || self.velocity.x.location() != Location::XFace
            || self.velocity.y.location() != Location::YFace
        {
            return Err(StepError::InvalidProperty(
                "expected cell-centred scalars and face-normal velocities",
            ));
        }
        if !state.max_abs().is_finite() {
            return Err(StepError::InvalidProperty("state must be finite"));
        }
        for (i, j) in self.capacity.cells() {
            let capacity = self.capacity.value(i as isize, j as isize);
            if !capacity.is_finite() || capacity <= 0.0 {
                return Err(StepError::InvalidProperty(
                    "capacity must be positive and finite",
                ));
            }
        }
        for (i, j) in self.diffusivity.cells() {
            let diffusivity = self.diffusivity.value(i as isize, j as isize);
            if !diffusivity.is_finite() || diffusivity < 0.0 {
                return Err(StepError::InvalidProperty(
                    "diffusivity must be non-negative and finite",
                ));
            }
        }
        if !self.velocity.max_speed().is_finite() {
            return Err(StepError::InvalidProperty("velocity must be finite"));
        }
        Ok(())
    }
}

/// Why a transport step or `dt` query could not be carried out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    /// `dt` was zero or negative.
    NonPositiveDt,
    /// `dt` was NaN or infinite.
    NonFiniteDt,
    /// A field was sampled on a different grid than the state.
    GridMismatch,
    /// A coefficient violated its physical domain.
    InvalidProperty(&'static str),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::NonPositiveDt => write!(f, "time step must be positive"),
            StepError::NonFiniteDt => write!(f, "time step must be finite"),
            StepError::GridMismatch => write!(f, "transport fields do not share the state's grid"),
            StepError::InvalidProperty(message) => {
                write!(f, "invalid transport coefficient: {message}")
            }
        }
    }
}

impl std::error::Error for StepError {}

/// Flux per unit area through every face, in conservative units.
///
/// For a bare scalar the units are `scalar · m/s`; for a temperature field they
/// are `capacity · K · m/s`, that is an energy flux. Positive values flow
/// towards `+x` or `+y`.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceFluxes {
    nx: usize,
    ny: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl FaceFluxes {
    fn new(grid: &Grid2D) -> Self {
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            x: vec![0.0; (grid.nx() + 1) * grid.ny()],
            y: vec![0.0; grid.nx() * (grid.ny() + 1)],
        }
    }

    /// Flux through `x` face `(i, j)` with `i` in `0..=nx`, `j` in `0..ny`.
    pub fn x_at(&self, i: usize, j: usize) -> f64 {
        self.x[i + j * (self.nx + 1)]
    }

    /// Flux through `y` face `(i, j)` with `i` in `0..nx`, `j` in `0..=ny`.
    pub fn y_at(&self, i: usize, j: usize) -> f64 {
        self.y[i + j * self.nx]
    }

    fn set_x(&mut self, i: usize, j: usize, value: f64) {
        self.x[i + j * (self.nx + 1)] = value;
    }

    fn set_y(&mut self, i: usize, j: usize, value: f64) {
        self.y[i + j * self.nx] = value;
    }

    /// Component-wise average with `other`.
    pub fn averaged(&self, other: &FaceFluxes) -> FaceFluxes {
        let mut out = self.clone();
        for (a, b) in out.x.iter_mut().zip(&other.x) {
            *a = 0.5 * (*a + *b);
        }
        for (a, b) in out.y.iter_mut().zip(&other.y) {
            *a = 0.5 * (*a + *b);
        }
        out
    }

    /// Boundary amounts moved in and out of the domain over `dt`, in the same
    /// conservative units as the fluxes.
    ///
    /// Both totals are non-negative magnitudes summed with Kahan compensation.
    pub fn boundary_balance(&self, grid: &Grid2D, dt: f64) -> FluxBalance {
        let mut inflow = KahanSum::new();
        let mut outflow = KahanSum::new();
        let record = |outward: f64, into_inflow: &mut KahanSum, into_outflow: &mut KahanSum| {
            if outward >= 0.0 {
                into_outflow.add(outward);
            } else {
                into_inflow.add(-outward);
            }
        };
        let area_x = grid.face_area_x() * dt;
        let area_y = grid.face_area_y() * dt;
        for j in 0..grid.ny() {
            record(-self.x_at(0, j) * area_x, &mut inflow, &mut outflow);
            record(self.x_at(grid.nx(), j) * area_x, &mut inflow, &mut outflow);
        }
        for i in 0..grid.nx() {
            record(-self.y_at(i, 0) * area_y, &mut inflow, &mut outflow);
            record(self.y_at(i, grid.ny()) * area_y, &mut inflow, &mut outflow);
        }
        FluxBalance {
            inflow: inflow.value(),
            outflow: outflow.value(),
        }
    }
}

/// Amounts crossing the domain boundary, both non-negative.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluxBalance {
    /// Scalar or energy amount entering the domain.
    pub inflow: f64,
    /// Scalar or energy amount leaving the domain.
    pub outflow: f64,
}

/// The result of one transport step.
#[derive(Clone, Debug)]
pub struct Step {
    /// State after the step.
    pub state: Scalar2D,
    /// Time-averaged face fluxes that produced it.
    pub fluxes: FaceFluxes,
    /// Step length in seconds.
    pub dt: f64,
}

/// Computes the face fluxes of `model` applied to `state`.
///
/// This is the single place where the discrete flux is defined; the GPU
/// backend must reproduce these numbers face by face.
///
/// Flow entering through a prescribed-value side carries the prescribed value.
pub fn face_fluxes(state: &Scalar2D, model: &AdvectionDiffusion) -> FaceFluxes {
    let (nx, ny) = (state.grid().nx(), state.grid().ny());
    let bounds = state.bounds();
    face_fluxes_with_inlets(
        state,
        model,
        &[
            Inlet::new(bounds.left, 0),
            Inlet::new(bounds.right, nx),
            Inlet::new(bounds.bottom, 0),
            Inlet::new(bounds.top, ny),
        ],
    )
}

/// The face index and value of a prescribed-value side; no value on any other
/// kind of side.
#[derive(Clone, Copy)]
pub(crate) struct Inlet {
    face: usize,
    value: Option<f64>,
}

impl Inlet {
    pub(crate) const NONE: Self = Self {
        face: 0,
        value: None,
    };

    pub(crate) fn new(side: Bc, face: usize) -> Self {
        let value = match side {
            Bc::Dirichlet(value) => Some(value),
            _ => None,
        };
        Self { face, value }
    }
}

/// Value the flow carries in through a `[low, high]` pair of sides at `face`,
/// or `None` away from an inlet.
pub(crate) fn inlet_value(sides: &[Inlet], face: usize, speed: f64) -> Option<f64> {
    let side = sides[usize::from(speed < 0.0)];
    side.value.filter(|_| side.face == face)
}

/// [`face_fluxes`] with the prescribed-value sides given as
/// `[left, right, bottom, top]`, for a padded brick whose own sides are not the
/// domain's.
pub(crate) fn face_fluxes_with_inlets(
    state: &Scalar2D,
    model: &AdvectionDiffusion,
    inlets: &[Inlet; 4],
) -> FaceFluxes {
    let grid = state.grid();
    let mut sample = state.clone();
    sample.apply_boundary();
    let mut velocity = model.velocity.clone();
    velocity.apply_boundary();

    let mut fluxes = FaceFluxes::new(grid);
    let dx = grid.dx();
    let dy = grid.dy();
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let speed = velocity.x_at(i as isize, j as isize);
            let phi = inlet_value(&inlets[..2], i, speed).unwrap_or_else(|| {
                face_value(
                    &sample,
                    Axis::X,
                    i as isize,
                    j as isize,
                    speed,
                    model.scheme,
                )
            });
            let advective =
                speed * phi * capacity_at(&model.capacity, i as isize, j as isize, speed, Axis::X);
            let conductivity = harmonic(
                conductivity_at(model, i as isize - 1, j as isize),
                conductivity_at(model, i as isize, j as isize),
            );
            let diffusive = -conductivity
                * (sample.value(i as isize, j as isize) - sample.value(i as isize - 1, j as isize))
                / dx;
            fluxes.set_x(i, j, advective + diffusive);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let speed = velocity.y_at(i as isize, j as isize);
            let phi = inlet_value(&inlets[2..], j, speed).unwrap_or_else(|| {
                face_value(
                    &sample,
                    Axis::Y,
                    i as isize,
                    j as isize,
                    speed,
                    model.scheme,
                )
            });
            let advective =
                speed * phi * capacity_at(&model.capacity, i as isize, j as isize, speed, Axis::Y);
            let conductivity = harmonic(
                conductivity_at(model, i as isize, j as isize - 1),
                conductivity_at(model, i as isize, j as isize),
            );
            let diffusive = -conductivity
                * (sample.value(i as isize, j as isize) - sample.value(i as isize, j as isize - 1))
                / dy;
            fluxes.set_y(i, j, advective + diffusive);
        }
    }
    fluxes
}

/// Capacity of the upwind cell, including across periodic boundaries.
fn capacity_at(capacity: &Scalar2D, i: isize, j: isize, speed: f64, axis: Axis) -> f64 {
    let (di, dj) = match axis {
        Axis::X => (1, 0),
        Axis::Y => (0, 1),
    };
    let upstream = if speed >= 0.0 {
        (i - di, j - dj)
    } else {
        (i, j)
    };
    coefficient_value(capacity, upstream.0, upstream.1)
}

/// Conductivity `capacity * alpha` of one cell.
fn conductivity_at(model: &AdvectionDiffusion, i: isize, j: isize) -> f64 {
    coefficient_value(&model.diffusivity, i, j) * coefficient_value(&model.capacity, i, j)
}

/// Material coefficients wrap on periodic axes. At a physical wall, extend
/// the adjacent material regardless of the boundary value of the scalar.
pub(crate) fn coefficient_index(index: isize, count: usize, low: Bc, high: Bc) -> isize {
    let count = count as isize;
    if index < 0 && matches!(low, Bc::Periodic) {
        count - 1
    } else if index >= count && matches!(high, Bc::Periodic) {
        0
    } else {
        index.clamp(0, count - 1)
    }
}

pub(crate) fn coefficient_value(field: &Scalar2D, i: isize, j: isize) -> f64 {
    let grid = field.grid();
    let b = field.bounds();
    field.value(
        coefficient_index(i, grid.nx(), b.left, b.right),
        coefficient_index(j, grid.ny(), b.bottom, b.top),
    )
}

impl Scalar2D {
    /// Advances the field by `dt` with the flux-form scheme in `model`.
    ///
    /// The state's own boundary conditions decide what enters through the
    /// domain boundary; the velocity and coefficient fields keep theirs.
    ///
    /// # Errors
    ///
    /// Returns [`StepError`] when `dt` is not a positive finite number or when
    /// `model` was built for a different grid or with invalid coefficients.
    pub fn advance(&self, model: &AdvectionDiffusion, dt: f64) -> Result<Step, StepError> {
        model.validate(self)?;
        if !dt.is_finite() {
            return Err(StepError::NonFiniteDt);
        }
        if dt <= 0.0 {
            return Err(StepError::NonPositiveDt);
        }
        let first = face_fluxes(self, model);
        match model.time {
            TimeScheme::Euler => Ok(Step {
                state: self.apply_fluxes(&first, model, dt),
                fluxes: first,
                dt,
            }),
            TimeScheme::Heun => {
                let predicted = self.apply_fluxes(&first, model, dt);
                let second = face_fluxes(&predicted, model);
                Ok(Step {
                    state: self.apply_averaged_fluxes(&first, &second, model, dt),
                    fluxes: first.averaged(&second),
                    dt,
                })
            }
        }
    }

    /// Applies `state + dt * (-div F) / capacity` for one flux field.
    pub(crate) fn apply_fluxes(
        &self,
        fluxes: &FaceFluxes,
        model: &AdvectionDiffusion,
        dt: f64,
    ) -> Scalar2D {
        self.update_with_fluxes(fluxes, model, dt, 0.0, None)
    }

    fn apply_averaged_fluxes(
        &self,
        first: &FaceFluxes,
        second: &FaceFluxes,
        model: &AdvectionDiffusion,
        dt: f64,
    ) -> Scalar2D {
        self.update_with_fluxes(first, model, 0.5 * dt, 0.5 * dt, Some(second))
    }

    fn update_with_fluxes(
        &self,
        first: &FaceFluxes,
        model: &AdvectionDiffusion,
        first_dt: f64,
        second_dt: f64,
        second: Option<&FaceFluxes>,
    ) -> Scalar2D {
        let grid = self.grid();
        let mut out = self.clone();
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let mut rate = first_dt * divergence_of(first, grid, i, j);
                if let Some(second) = second {
                    rate += second_dt * divergence_of(second, grid, i, j);
                }
                let capacity = model.capacity.value(i as isize, j as isize);
                let value = self.value(i as isize, j as isize) - rate / capacity;
                out.set(i, j, [value]);
            }
        }
        out.set_bounds(self.bounds());
        out
    }
}

/// `div F` at cell `(i, j)` using the flux arrays.
pub(crate) fn divergence_of(fluxes: &FaceFluxes, grid: &Grid2D, i: usize, j: usize) -> f64 {
    let flux_x = (fluxes.x_at(i + 1, j) - fluxes.x_at(i, j)) / grid.dx();
    let flux_y = (fluxes.y_at(i, j + 1) - fluxes.y_at(i, j)) / grid.dy();
    flux_x + flux_y
}

#[derive(Clone, Copy)]
enum Axis {
    X,
    Y,
}

/// Monotone (minmod) slope limiter.
///
/// Returns `0` when the two slopes disagree in sign — the cell sits on a local
/// extremum — and otherwise the smaller magnitude, so the limited slope is
/// never steeper than either one-sided difference.
#[inline]
pub(crate) fn minmod(upwind_difference: f64, downwind_difference: f64) -> f64 {
    if upwind_difference * downwind_difference <= 0.0 {
        0.0
    } else if upwind_difference.abs() < downwind_difference.abs() {
        upwind_difference
    } else {
        downwind_difference
    }
}

/// TVD-limited second-order upwind face value.
///
/// `upstream` and `far` are the two cells behind the face and `downstream` is
/// the cell ahead of it. The unlimited reconstruction is
/// `upstream + 0.5 * (upstream - far)`; limiting the slope to
/// `minmod(upstream - far, downstream - upstream)` keeps the face value inside
/// the bracket `[min(upstream, downstream), max(upstream, downstream)]`, so the
/// flux cannot manufacture a new extremum at the face.
#[inline]
pub(crate) fn limited_upwind_face(upstream: f64, far: f64, downstream: f64) -> f64 {
    upstream + 0.5 * minmod(upstream - far, downstream - upstream)
}

fn face_value(
    sample: &Scalar2D,
    axis: Axis,
    i: isize,
    j: isize,
    speed: f64,
    scheme: AdvectionScheme,
) -> f64 {
    let (di, dj) = match axis {
        Axis::X => (1, 0),
        Axis::Y => (0, 1),
    };
    // Face `(i, j)` sits on the low side of cell `(i, j)` (see
    // `divergence_of`). For positive speed the upstream cell is the one before
    // the face, `(i - di, j - dj)`; for negative speed it is the one after it,
    // `(i, j)`. Reading `(i + di, j + dj)` for negative speed skips the
    // adjacent cell and shifts the profile two cells per step.
    let near = if speed >= 0.0 {
        (i - di, j - dj)
    } else {
        (i, j)
    };
    let first = sample.value(near.0, near.1);
    match scheme {
        AdvectionScheme::Upwind => first,
        AdvectionScheme::SecondOrderUpwind => {
            let far = if speed >= 0.0 {
                (i - 2 * di, j - 2 * dj)
            } else {
                (i + di, j + dj)
            };
            1.5 * first - 0.5 * sample.value(far.0, far.1)
        }
        AdvectionScheme::LimitedSecondOrderUpwind => {
            let (far, down) = if speed >= 0.0 {
                ((i - 2 * di, j - 2 * dj), (i, j))
            } else {
                ((i + di, j + dj), (i - di, j - dj))
            };
            limited_upwind_face(
                first,
                sample.value(far.0, far.1),
                sample.value(down.0, down.1),
            )
        }
    }
}

pub(crate) fn harmonic(a: f64, b: f64) -> f64 {
    let product = 2.0 * a * b;
    if product.is_normal() {
        return product / (a + b);
    }
    // The intermediate product can underflow or overflow even when the
    // harmonic mean is representable. Scale by the smaller coefficient.
    let lo = a.min(b);
    if lo == 0.0 {
        return 0.0;
    }
    lo * (2.0 / (1.0 + lo / a.max(b)))
}

#[cfg(test)]
mod tests {
    use super::{AdvectionDiffusion, TimeScheme};
    use crate::field::{FaceVector2D, Scalar2D};
    use crate::grid::{Bounds, Grid2D, Location};

    #[test]
    fn diffusion_never_increases_the_average() {
        let grid = Grid2D::square(1.0, 20).unwrap();
        let mut field = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        field.set_bounds(Bounds::dirichlet(0.0));
        let model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 0.01);
        let step = field.advance(&model, 0.001).unwrap();
        assert!(step.state.max_abs() <= 1.0 + 1e-14);
        assert!(step.state.value(0, 0) < 1.0);
        assert!(step.state.value(19, 19) < 1.0);
    }

    #[test]
    fn heun_and_euler_are_both_flux_conservative() {
        let grid = Grid2D::square(1.0, 24).unwrap();
        let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
            (-((x - 0.3) * (x - 0.3) + (y - 0.7) * (y - 0.7)) / 0.01).exp()
        });
        for time in [TimeScheme::Euler, TimeScheme::Heun] {
            let mut model = AdvectionDiffusion::uniform(&grid, [0.2, -0.1], 0.0);
            model.time = time;
            let step = field.advance(&model, 0.005).unwrap();
            let before = field.volume_integral();
            let after = step.state.volume_integral();
            let balance = step.fluxes.boundary_balance(&grid, 0.005);
            let explained = before - balance.outflow + balance.inflow;
            assert!((explained - after).abs() <= 1e-13 * before.abs().max(1.0));
        }
    }

    #[test]
    fn material_model_conserves_energy() {
        let grid = Grid2D::square(1.0, 32).unwrap();
        let water = crate::material::Material::water();
        let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
            300.0 + 50.0 * (-((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)) / 0.02).exp()
        });
        field.set_bounds(Bounds::neumann());
        let model = AdvectionDiffusion::for_material(&grid, [0.05, -0.02], &water)
            .with_bounds(Bounds::neumann());
        let capacity = crate::conservation::HeatCapacity::uniform(&grid, &water);
        let before = capacity.energy(&field);
        let mut ledger = crate::conservation::ConservationLedger::new();
        ledger.begin_energy(&field, &capacity);
        let mut state = field;
        for _ in 0..20 {
            let step = state.advance(&model, 0.002).unwrap();
            ledger.account_flux(&step.fluxes, 0.002);
            state = step.state;
        }
        let report = ledger.finish(None, Some((&state, &capacity)));
        println!("{report}");
        assert!(report.energy_drift_relative() < 1e-13);
        let explained = before - report.energy_out + report.energy_in;
        assert!((capacity.energy(&state) - explained).abs() < 1e-9 * before.abs());
    }

    #[test]
    fn non_positive_dt_is_rejected() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let field = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        let model = AdvectionDiffusion::uniform(&grid, [1.0, 0.0], 0.1);
        assert!(field.advance(&model, 0.0).is_err());
        assert!(field.advance(&model, -0.1).is_err());
        assert!(field.advance(&model, f64::NAN).is_err());
    }

    #[test]
    fn mismatched_grid_is_rejected() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let other = Grid2D::square(2.0, 8).unwrap();
        let field = Scalar2D::constant(grid, Location::Cell, 1.0);
        let model = AdvectionDiffusion {
            velocity: FaceVector2D::uniform(&other, [1.0, 0.0]),
            diffusivity: Scalar2D::constant(other.clone(), Location::Cell, 0.1),
            capacity: Scalar2D::constant(other, Location::Cell, 1.0),
            scheme: Default::default(),
            time: Default::default(),
        };
        assert!(field.advance(&model, 0.01).is_err());
    }

    #[test]
    fn limiter_is_inactive_on_a_ramp_and_clamps_across_a_jump() {
        use super::limited_upwind_face;
        // Equal one-sided differences: the limiter passes the second-order
        // slope through unchanged (`up + 0.5 * (up - far)`).
        assert!((limited_upwind_face(1.0, 0.0, 2.0) - 1.5).abs() < 1e-15);
        // A jump: the two differences disagree, so the slope vanishes and the
        // face value is the upstream value.
        assert_eq!(limited_upwind_face(1.0, 1.0, 0.0), 1.0);
        // A local extremum on the upstream cell: the slope is clipped to zero
        // instead of extrapolating past the peak.
        assert_eq!(limited_upwind_face(2.0, 1.0, 1.5), 2.0);
    }

    #[test]
    fn limited_scheme_matches_second_order_on_a_smooth_ramp() {
        use super::{AdvectionScheme, face_fluxes};
        let grid = Grid2D::square(1.0, 8).unwrap();
        let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| 2.0 * x - 3.0 * y);
        field.set_bounds(crate::grid::Bounds::periodic());
        let unlimited = AdvectionDiffusion::uniform(&grid, [0.3, -0.2], 0.0)
            .with_scheme(AdvectionScheme::SecondOrderUpwind)
            .with_bounds(crate::grid::Bounds::periodic());
        let mut limited = unlimited.clone();
        limited.scheme = AdvectionScheme::LimitedSecondOrderUpwind;

        let a = face_fluxes(&field, &unlimited);
        let b = face_fluxes(&field, &limited);
        let mut worst = 0.0f64;
        // Skip faces whose upwind stencil reads the periodic wrap, where the
        // ramp jumps rather than continuing linearly.
        for j in 0..grid.ny() {
            for i in 2..grid.nx() {
                worst = worst.max((a.x_at(i, j) - b.x_at(i, j)).abs());
            }
        }
        // The `y` velocity is negative, so its stencil reads `j` and `j + 1`.
        for j in 1..grid.ny() - 1 {
            for i in 0..grid.nx() {
                worst = worst.max((a.y_at(i, j) - b.y_at(i, j)).abs());
            }
        }
        assert!(
            worst <= 1e-12,
            "the limiter must be inactive on a linear profile: max flux difference {worst:e}"
        );
    }
}
