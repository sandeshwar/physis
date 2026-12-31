//! Flux-form advection–diffusion in three dimensions.
//!
//! This is the direct extension of [`crate::flux`] and [`crate::timestep`] to a
//! [`Grid3D`]. The scalar transport law is
//!
//! ```text
//! capacity * dphi/dt + div(F) = 0,   F = capacity * u phi - k grad(phi)
//! ```
//!
//! with `k = capacity * alpha` the conductivity. The face flux is therefore
//! already in conservative units: the harmonic mean of the two adjacent
//! conductivities makes the diffusive flux the same energy on both sides of a
//! material interface, and the upwind cell's capacity weights the advective
//! flux. The update divides by the cell capacity exactly once, so no
//! capacity-weighted quantity is applied twice. Every face flux is computed
//! once and applied with opposite sign to its two cells, so the interior sum
//! telescopes and only the domain boundary can change the conserved total.
//!
//! [`AdvectionDiffusion3D`] carries the velocity, diffusivity and capacity
//! fields; [`Scalar3D::advance`] performs a forward Euler or two-stage Heun
//! step; [`CflControl3D`] supplies the explicit stability limit; and
//! [`ConservationLedger3D`] audits mass or energy with Kahan-compensated sums.
//!
//! [`Sphere3D`] rebuilds the 2D hot-steel-sphere case in a cube so the 3D path
//! can be checked against the 2D reference for a problem that is effectively
//! two-dimensional.

use std::fmt;

use crate::case::{SPHERE_RADIUS, SPHERE_TEMPERATURE, TANK_EXTENT, WATER_TEMPERATURE};
use crate::field3d::{FaceVector3D, Scalar3D};
use crate::flux::{
    AdvectionScheme, FluxBalance, Inlet, StepError, TimeScheme, coefficient_index, harmonic,
    inlet_value,
};
use crate::grid::GridError;
use crate::grid3d::{Bounds3D, Grid3D, Location3D, Region3D};
use crate::kahan::KahanSum;
use crate::material::Material;

/// Centre of the 3D steel sphere, the 2D `(1, 1)` centre lifted to `z = 1`.
pub const SPHERE_CENTRE_3D: [f64; 3] = [0.5 * TANK_EXTENT, 0.5 * TANK_EXTENT, 0.5 * TANK_EXTENT];

/// Everything a 3D scalar transport step needs besides the state.
#[derive(Clone, Debug, PartialEq)]
pub struct AdvectionDiffusion3D {
    /// Staggered velocity in m/s.
    pub velocity: FaceVector3D,
    /// Per-cell diffusivity in m²/s.
    pub diffusivity: Scalar3D,
    /// Per-cell capacity in J/(m³·K); `1` for a bare scalar.
    pub capacity: Scalar3D,
    /// Advective face reconstruction.
    pub scheme: AdvectionScheme,
    /// Time integrator.
    pub time: TimeScheme,
}

impl AdvectionDiffusion3D {
    /// Uniform advection–diffusion on `grid`.
    pub fn uniform(grid: &Grid3D, velocity: [f64; 3], diffusivity: f64) -> Self {
        let mut speed = FaceVector3D::uniform(grid, velocity);
        speed.set_bounds(Bounds3D::default());
        Self {
            velocity: speed,
            diffusivity: Scalar3D::constant(grid.clone(), Location3D::Cell, diffusivity),
            capacity: Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0),
            scheme: AdvectionScheme::default(),
            time: TimeScheme::default(),
        }
    }

    /// Uniform flow through a single material.
    ///
    /// The diffusivity is `k / (rho cp)` and the capacity `rho cp`, so the
    /// update conserves thermal energy `sum(rho cp T volume)`.
    pub fn for_material(grid: &Grid3D, velocity: [f64; 3], material: &Material) -> Self {
        let mut model = Self::uniform(grid, velocity, material.thermal_diffusivity());
        model.capacity = Scalar3D::constant(
            grid.clone(),
            Location3D::Cell,
            material.volumetric_heat_capacity(),
        );
        model
    }

    /// Builds a model from a velocity and a diffusivity field, capacity `1`.
    pub fn from_fields(velocity: FaceVector3D, diffusivity: Scalar3D) -> Self {
        let capacity = Scalar3D::constant(diffusivity.grid().clone(), Location3D::Cell, 1.0);
        Self {
            velocity,
            diffusivity,
            capacity,
            scheme: AdvectionScheme::default(),
            time: TimeScheme::default(),
        }
    }

    /// Replaces the per-cell capacity (for example with volumetric heat capacity).
    pub fn with_capacity(mut self, capacity: Scalar3D) -> Self {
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
    pub fn with_bounds(mut self, bounds: Bounds3D) -> Self {
        self.velocity.set_bounds(bounds);
        self.diffusivity.set_bounds(bounds);
        self.capacity.set_bounds(bounds);
        self
    }

    /// Checks that every field belongs to `state`'s grid and that the
    /// coefficients are usable, without touching the state.
    pub fn validate(&self, state: &Scalar3D) -> Result<(), StepError> {
        let grid = state.grid();
        if !self.velocity.x.on_grid(grid)
            || !self.velocity.y.on_grid(grid)
            || !self.velocity.z.on_grid(grid)
            || !self.diffusivity.on_grid(grid)
            || !self.capacity.on_grid(grid)
        {
            return Err(StepError::GridMismatch);
        }
        if state.location() != Location3D::Cell
            || self.capacity.location() != Location3D::Cell
            || self.diffusivity.location() != Location3D::Cell
            || self.velocity.x.location() != Location3D::XFace
            || self.velocity.y.location() != Location3D::YFace
            || self.velocity.z.location() != Location3D::ZFace
        {
            return Err(StepError::InvalidProperty(
                "expected cell-centred scalars and face-normal velocities",
            ));
        }
        if !state.max_abs().is_finite() {
            return Err(StepError::InvalidProperty("state must be finite"));
        }
        for (i, j, k) in self.capacity.cells() {
            let capacity = self.capacity.value(i as isize, j as isize, k as isize);
            if !capacity.is_finite() || capacity <= 0.0 {
                return Err(StepError::InvalidProperty(
                    "capacity must be positive and finite",
                ));
            }
        }
        for (i, j, k) in self.diffusivity.cells() {
            let diffusivity = self.diffusivity.value(i as isize, j as isize, k as isize);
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

/// Flux per unit area through every 3D face, in conservative units.
///
/// Positive values flow towards `+x`, `+y` or `+z`.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceFluxes3D {
    nx: usize,
    ny: usize,
    nz: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl FaceFluxes3D {
    fn new(grid: &Grid3D) -> Self {
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        Self {
            nx,
            ny,
            nz,
            x: vec![0.0; (nx + 1) * ny * nz],
            y: vec![0.0; nx * (ny + 1) * nz],
            z: vec![0.0; nx * ny * (nz + 1)],
        }
    }

    /// Flux through `x` face `(i, j, k)` with `i` in `0..=nx`.
    pub fn x_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.x[i + j * (self.nx + 1) + k * (self.nx + 1) * self.ny]
    }

    /// Flux through `y` face `(i, j, k)` with `j` in `0..=ny`.
    pub fn y_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.y[i + j * self.nx + k * self.nx * (self.ny + 1)]
    }

    /// Flux through `z` face `(i, j, k)` with `k` in `0..=nz`.
    pub fn z_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.z[i + j * self.nx + k * self.nx * self.ny]
    }

    fn set_x(&mut self, i: usize, j: usize, k: usize, value: f64) {
        self.x[i + j * (self.nx + 1) + k * (self.nx + 1) * self.ny] = value;
    }

    fn set_y(&mut self, i: usize, j: usize, k: usize, value: f64) {
        self.y[i + j * self.nx + k * self.nx * (self.ny + 1)] = value;
    }

    fn set_z(&mut self, i: usize, j: usize, k: usize, value: f64) {
        self.z[i + j * self.nx + k * self.nx * self.ny] = value;
    }

    /// Component-wise average with `other`.
    pub fn averaged(&self, other: &FaceFluxes3D) -> FaceFluxes3D {
        let mut out = self.clone();
        for (a, b) in out.x.iter_mut().zip(&other.x) {
            *a = 0.5 * (*a + *b);
        }
        for (a, b) in out.y.iter_mut().zip(&other.y) {
            *a = 0.5 * (*a + *b);
        }
        for (a, b) in out.z.iter_mut().zip(&other.z) {
            *a = 0.5 * (*a + *b);
        }
        out
    }

    /// Boundary amounts moved in and out of the domain over `dt`, in the same
    /// conservative units as the fluxes.
    pub fn boundary_balance(&self, grid: &Grid3D, dt: f64) -> FluxBalance {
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
        let area_z = grid.face_area_z() * dt;
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                record(-self.x_at(0, j, k) * area_x, &mut inflow, &mut outflow);
                record(
                    self.x_at(grid.nx(), j, k) * area_x,
                    &mut inflow,
                    &mut outflow,
                );
            }
        }
        for k in 0..grid.nz() {
            for i in 0..grid.nx() {
                record(-self.y_at(i, 0, k) * area_y, &mut inflow, &mut outflow);
                record(
                    self.y_at(i, grid.ny(), k) * area_y,
                    &mut inflow,
                    &mut outflow,
                );
            }
        }
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                record(-self.z_at(i, j, 0) * area_z, &mut inflow, &mut outflow);
                record(
                    self.z_at(i, j, grid.nz()) * area_z,
                    &mut inflow,
                    &mut outflow,
                );
            }
        }
        FluxBalance {
            inflow: inflow.value(),
            outflow: outflow.value(),
        }
    }
}

/// The result of one 3D transport step.
#[derive(Clone, Debug)]
pub struct Step3D {
    /// State after the step.
    pub state: Scalar3D,
    /// Time-averaged face fluxes that produced it.
    pub fluxes: FaceFluxes3D,
    /// Step length in seconds.
    pub dt: f64,
}

/// Computes the face fluxes of `model` applied to `state`.
///
/// This is the single place where the 3D discrete flux is defined; the GPU
/// backend must reproduce these numbers face by face.
///
/// Flow entering through a prescribed-value side carries the prescribed value.
pub fn face_fluxes3d(state: &Scalar3D, model: &AdvectionDiffusion3D) -> FaceFluxes3D {
    let grid = state.grid();
    let bounds = state.bounds();
    face_fluxes3d_with_inlets(
        state,
        model,
        &[
            Inlet::new(bounds.left, 0),
            Inlet::new(bounds.right, grid.nx()),
            Inlet::new(bounds.bottom, 0),
            Inlet::new(bounds.top, grid.ny()),
            Inlet::new(bounds.back, 0),
            Inlet::new(bounds.front, grid.nz()),
        ],
    )
}

/// [`face_fluxes3d`] with the prescribed-value sides given as
/// `[left, right, bottom, top, back, front]`, for a padded brick whose own
/// sides are not the domain's.
pub(crate) fn face_fluxes3d_with_inlets(
    state: &Scalar3D,
    model: &AdvectionDiffusion3D,
    inlets: &[Inlet; 6],
) -> FaceFluxes3D {
    let grid = state.grid();
    let mut sample = state.clone();
    sample.apply_boundary();
    let mut velocity = model.velocity.clone();
    velocity.apply_boundary();

    let mut fluxes = FaceFluxes3D::new(grid);
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                let speed = velocity.x_at(ii, jj, kk);
                let phi = inlet_value(&inlets[..2], i, speed).unwrap_or_else(|| {
                    face_value(&sample, Axis3D::X, ii, jj, kk, speed, model.scheme)
                });
                let advective =
                    speed * phi * capacity_at(&model.capacity, ii, jj, kk, speed, Axis3D::X);
                let conductivity = harmonic(
                    conductivity_at(model, ii - 1, jj, kk),
                    conductivity_at(model, ii, jj, kk),
                );
                let diffusive =
                    -conductivity * (sample.value(ii, jj, kk) - sample.value(ii - 1, jj, kk)) / dx;
                fluxes.set_x(i, j, k, advective + diffusive);
            }
        }
    }
    for k in 0..grid.nz() {
        for j in 0..=grid.ny() {
            for i in 0..grid.nx() {
                let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                let speed = velocity.y_at(ii, jj, kk);
                let phi = inlet_value(&inlets[2..4], j, speed).unwrap_or_else(|| {
                    face_value(&sample, Axis3D::Y, ii, jj, kk, speed, model.scheme)
                });
                let advective =
                    speed * phi * capacity_at(&model.capacity, ii, jj, kk, speed, Axis3D::Y);
                let conductivity = harmonic(
                    conductivity_at(model, ii, jj - 1, kk),
                    conductivity_at(model, ii, jj, kk),
                );
                let diffusive =
                    -conductivity * (sample.value(ii, jj, kk) - sample.value(ii, jj - 1, kk)) / dy;
                fluxes.set_y(i, j, k, advective + diffusive);
            }
        }
    }
    for k in 0..=grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let (ii, jj, kk) = (i as isize, j as isize, k as isize);
                let speed = velocity.z_at(ii, jj, kk);
                let phi = inlet_value(&inlets[4..], k, speed).unwrap_or_else(|| {
                    face_value(&sample, Axis3D::Z, ii, jj, kk, speed, model.scheme)
                });
                let advective =
                    speed * phi * capacity_at(&model.capacity, ii, jj, kk, speed, Axis3D::Z);
                let conductivity = harmonic(
                    conductivity_at(model, ii, jj, kk - 1),
                    conductivity_at(model, ii, jj, kk),
                );
                let diffusive =
                    -conductivity * (sample.value(ii, jj, kk) - sample.value(ii, jj, kk - 1)) / dz;
                fluxes.set_z(i, j, k, advective + diffusive);
            }
        }
    }
    fluxes
}

/// Capacity of the upwind cell, including across periodic boundaries.
fn capacity_at(capacity: &Scalar3D, i: isize, j: isize, k: isize, speed: f64, axis: Axis3D) -> f64 {
    let (di, dj, dk) = axis.offset();
    let upstream = if speed >= 0.0 {
        (i - di, j - dj, k - dk)
    } else {
        (i, j, k)
    };
    coefficient_value3d(capacity, upstream.0, upstream.1, upstream.2)
}

/// Conductivity `capacity * alpha` of one cell.
fn conductivity_at(model: &AdvectionDiffusion3D, i: isize, j: isize, k: isize) -> f64 {
    coefficient_value3d(&model.diffusivity, i, j, k) * coefficient_value3d(&model.capacity, i, j, k)
}

pub(crate) fn coefficient_value3d(field: &Scalar3D, i: isize, j: isize, k: isize) -> f64 {
    let grid = field.grid();
    let b = field.bounds();
    field.value(
        coefficient_index(i, grid.nx(), b.left, b.right),
        coefficient_index(j, grid.ny(), b.bottom, b.top),
        coefficient_index(k, grid.nz(), b.back, b.front),
    )
}

impl Scalar3D {
    /// Advances the field by `dt` with the flux-form scheme in `model`.
    ///
    /// The state's own boundary conditions decide what enters through the
    /// domain boundary; the velocity and coefficient fields keep theirs.
    ///
    /// # Errors
    ///
    /// Returns [`StepError`] when `dt` is not a positive finite number or when
    /// `model` was built for a different grid or with invalid coefficients.
    pub fn advance(&self, model: &AdvectionDiffusion3D, dt: f64) -> Result<Step3D, StepError> {
        model.validate(self)?;
        if !dt.is_finite() {
            return Err(StepError::NonFiniteDt);
        }
        if dt <= 0.0 {
            return Err(StepError::NonPositiveDt);
        }
        let first = face_fluxes3d(self, model);
        match model.time {
            TimeScheme::Euler => Ok(Step3D {
                state: self.apply_fluxes(&first, model, dt),
                fluxes: first,
                dt,
            }),
            TimeScheme::Heun => {
                let predicted = self.apply_fluxes(&first, model, dt);
                let second = face_fluxes3d(&predicted, model);
                Ok(Step3D {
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
        fluxes: &FaceFluxes3D,
        model: &AdvectionDiffusion3D,
        dt: f64,
    ) -> Scalar3D {
        self.update_with_fluxes(fluxes, model, dt, 0.0, None)
    }

    fn apply_averaged_fluxes(
        &self,
        first: &FaceFluxes3D,
        second: &FaceFluxes3D,
        model: &AdvectionDiffusion3D,
        dt: f64,
    ) -> Scalar3D {
        self.update_with_fluxes(first, model, 0.5 * dt, 0.5 * dt, Some(second))
    }

    fn update_with_fluxes(
        &self,
        first: &FaceFluxes3D,
        model: &AdvectionDiffusion3D,
        first_dt: f64,
        second_dt: f64,
        second: Option<&FaceFluxes3D>,
    ) -> Scalar3D {
        let grid = self.grid();
        let mut out = self.clone();
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let mut rate = first_dt * divergence_of(first, grid, i, j, k);
                    if let Some(second) = second {
                        rate += second_dt * divergence_of(second, grid, i, j, k);
                    }
                    let capacity = model.capacity.value(i as isize, j as isize, k as isize);
                    let value = self.value(i as isize, j as isize, k as isize) - rate / capacity;
                    out.set(i, j, k, [value]);
                }
            }
        }
        out.set_bounds(self.bounds());
        out
    }
}

/// `div F` at cell `(i, j, k)` using the flux arrays.
pub(crate) fn divergence_of(
    fluxes: &FaceFluxes3D,
    grid: &Grid3D,
    i: usize,
    j: usize,
    k: usize,
) -> f64 {
    let flux_x = (fluxes.x_at(i + 1, j, k) - fluxes.x_at(i, j, k)) / grid.dx();
    let flux_y = (fluxes.y_at(i, j + 1, k) - fluxes.y_at(i, j, k)) / grid.dy();
    let flux_z = (fluxes.z_at(i, j, k + 1) - fluxes.z_at(i, j, k)) / grid.dz();
    flux_x + flux_y + flux_z
}

#[derive(Clone, Copy)]
enum Axis3D {
    X,
    Y,
    Z,
}

impl Axis3D {
    fn offset(self) -> (isize, isize, isize) {
        match self {
            Axis3D::X => (1, 0, 0),
            Axis3D::Y => (0, 1, 0),
            Axis3D::Z => (0, 0, 1),
        }
    }
}

fn face_value(
    sample: &Scalar3D,
    axis: Axis3D,
    i: isize,
    j: isize,
    k: isize,
    speed: f64,
    scheme: AdvectionScheme,
) -> f64 {
    let (di, dj, dk) = axis.offset();
    // Face `(i, j, k)` sits on the low side of cell `(i, j, k)` (see
    // `divergence_of`). For positive speed the upstream cell is the one before
    // the face, `(i - di, j - dj, k - dk)`; for negative speed it is the one
    // after it, `(i, j, k)`. Reading `(i + di, j + dj, k + dk)` for negative
    // speed skips the adjacent cell and shifts the profile two cells per step.
    let near = if speed >= 0.0 {
        (i - di, j - dj, k - dk)
    } else {
        (i, j, k)
    };
    let first = sample.value(near.0, near.1, near.2);
    match scheme {
        AdvectionScheme::Upwind => first,
        AdvectionScheme::SecondOrderUpwind => {
            let far = if speed >= 0.0 {
                (i - 2 * di, j - 2 * dj, k - 2 * dk)
            } else {
                (i + di, j + dj, k + dk)
            };
            1.5 * first - 0.5 * sample.value(far.0, far.1, far.2)
        }
        AdvectionScheme::LimitedSecondOrderUpwind => {
            let (far, down) = if speed >= 0.0 {
                ((i - 2 * di, j - 2 * dj, k - 2 * dk), (i, j, k))
            } else {
                ((i + di, j + dj, k + dk), (i - di, j - dj, k - dk))
            };
            crate::flux::limited_upwind_face(
                first,
                sample.value(far.0, far.1, far.2),
                sample.value(down.0, down.1, down.2),
            )
        }
    }
}

/// Builds a stable `dt` from the local velocity and diffusivity in 3D.
///
/// The CFL number of a cell is
///
/// ```text
/// CFL = dt * (|u_x,east| + |u_x,west|) / dx
///          + dt * (|u_y,north| + |u_y,south|) / dy
///          + dt * (|u_z,front| + |u_z,back|) / dz
///          + 2 * alpha * dt * (1/dx² + 1/dy² + 1/dz²)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CflControl3D {
    /// Largest admissible local CFL number.
    pub max_courant: f64,
}

impl CflControl3D {
    /// Default CFL control clamped into `(0, 1]`; a non-finite value falls back
    /// to 0.5.
    pub fn new(max_courant: f64) -> Self {
        let max_courant = if max_courant.is_finite() && max_courant > 0.0 {
            max_courant.min(1.0)
        } else {
            0.5
        };
        Self { max_courant }
    }

    /// Per-cell CFL number for a step of `dt`.
    ///
    /// The diffusive part uses the cell's own diffusivity, although a face next
    /// to a better conductor carries up to twice the cell's conductivity. It is
    /// still a bound: `k_f (a - b)^2 <= 2 (k_a a^2 + k_b b^2)` for the harmonic
    /// mean `k_f`, so the capacity-weighted norm cannot grow while this number
    /// is at most one. Above one half it can overshoot next to such a face.
    pub fn local_cfl(&self, model: &AdvectionDiffusion3D, dt: f64) -> Scalar3D {
        let grid = model.diffusivity.grid().clone();
        let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
        let mut cfl = Scalar3D::cell(grid.clone());
        let mut velocity = model.velocity.clone();
        velocity.apply_boundary();
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let (i, j, k) = (i as isize, j as isize, k as isize);
                    let speed = (velocity.x_at(i, j, k).abs() + velocity.x_at(i + 1, j, k).abs())
                        / dx
                        + (velocity.y_at(i, j, k).abs() + velocity.y_at(i, j + 1, k).abs()) / dy
                        + (velocity.z_at(i, j, k).abs() + velocity.z_at(i, j, k + 1).abs()) / dz;
                    let alpha = model.diffusivity.value(i, j, k);
                    let diffusive =
                        2.0 * alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));
                    cfl.set_value(i as usize, j as usize, k as usize, (speed + diffusive) * dt);
                }
            }
        }
        cfl
    }

    /// Largest stable step, or `None` when the domain is at rest and has no
    /// diffusivity (no limit).
    pub fn stable_dt(&self, model: &AdvectionDiffusion3D) -> Option<f64> {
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
    /// The end-of-step CFL `2 (|v| + a dt) dt / h <= max_courant` gives the
    /// quadratic bound `a dt² + |v| dt - max_courant h / 2 <= 0`, the same
    /// bound the runtime's 3D coupled clamp uses; `h` is the smallest cell
    /// size. A non-positive or non-finite acceleration leaves the
    /// velocity-and-diffusion limit unchanged; a positive acceleration always
    /// yields a finite limit, even for a fluid at rest.
    pub fn stable_dt_with_acceleration(
        &self,
        model: &AdvectionDiffusion3D,
        acceleration: f64,
    ) -> Option<f64> {
        let base = self.stable_dt(model);
        if !acceleration.is_finite() || acceleration <= 0.0 {
            return base;
        }
        let grid = model.diffusivity.grid();
        let cell = grid.dx().min(grid.dy()).min(grid.dz());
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
    pub fn clamp_dt(&self, requested: f64, model: &AdvectionDiffusion3D) -> Result<f64, StepError> {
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
        model: &AdvectionDiffusion3D,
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

impl Default for CflControl3D {
    fn default() -> Self {
        Self::new(0.5)
    }
}

/// Per-cell volumetric heat capacity, `rho * cp` in J/(m³·K).
#[derive(Clone, Debug, PartialEq)]
pub struct HeatCapacity3D {
    field: Scalar3D,
}

impl HeatCapacity3D {
    /// The same capacity in every cell.
    pub fn uniform(grid: &Grid3D, material: &Material) -> Self {
        let value = material.volumetric_heat_capacity();
        Self {
            field: Scalar3D::constant(grid.clone(), Location3D::Cell, value),
        }
    }

    /// Zero capacity everywhere; build piecewise materials with
    /// [`HeatCapacity3D::assign`].
    pub fn zeroed(grid: &Grid3D) -> Self {
        Self {
            field: Scalar3D::cell(grid.clone()),
        }
    }

    /// Assigns a material's capacity to every cell of `region`.
    pub fn assign(&mut self, region: &Region3D, material: &Material) {
        self.assign_weighted(region, material, 1.0);
    }

    /// Assigns a material with a per-cell volume weight. A moving mask may
    /// cover a different number of cells while representing a fixed volume.
    pub fn assign_weighted(&mut self, region: &Region3D, material: &Material, weight: f64) {
        let value = material.volumetric_heat_capacity() * weight;
        for (i, j, k) in region.cells() {
            self.field.set_value(i, j, k, value);
        }
    }

    /// Capacity of cell `(i, j, k)`.
    pub fn at(&self, i: isize, j: isize, k: isize) -> f64 {
        self.field.value(i, j, k)
    }

    /// The underlying field, for building a transport model.
    pub fn field(&self) -> &Scalar3D {
        &self.field
    }

    /// Thermal energy `sum(rho cp T volume)`, summed with compensation.
    pub fn energy(&self, temperature: &Scalar3D) -> f64 {
        assert!(
            self.field.on_grid(temperature.grid()),
            "heat capacity and temperature live on different grids"
        );
        let grid = self.field.grid();
        let volume = grid.volume();
        let mut sum = KahanSum::new();
        for (i, j, k) in grid.iter_cells() {
            let capacity = self.field.value(i as isize, j as isize, k as isize);
            let value = temperature.value(i as isize, j as isize, k as isize);
            sum.add(capacity * value * volume);
        }
        sum.value()
    }
}

/// Running record of 3D boundary amounts between an initial and a final state.
#[derive(Clone, Debug, Default)]
pub struct ConservationLedger3D {
    grid: Option<Grid3D>,
    mass_initial: f64,
    energy_initial: f64,
    track_mass: bool,
    track_energy: bool,
    mass_in: KahanSum,
    mass_out: KahanSum,
    energy_in: KahanSum,
    energy_out: KahanSum,
}

impl ConservationLedger3D {
    /// An empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the scalar's total volume integral as the initial mass.
    pub fn begin_scalar(&mut self, scalar: &Scalar3D) {
        self.grid = Some(scalar.grid().clone());
        self.mass_initial = scalar.volume_integral();
        self.track_mass = true;
    }

    /// Records the temperature field's energy as the initial energy.
    pub fn begin_energy(&mut self, temperature: &Scalar3D, capacity: &HeatCapacity3D) {
        self.grid = Some(temperature.grid().clone());
        self.energy_initial = capacity.energy(temperature);
        self.track_energy = true;
    }

    /// Adds the amounts crossing the boundary over `dt`.
    pub fn account_flux(&mut self, fluxes: &FaceFluxes3D, dt: f64) {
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
        scalar: Option<&Scalar3D>,
        energy: Option<(&Scalar3D, &HeatCapacity3D)>,
    ) -> ConservationReport3D {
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
        ConservationReport3D {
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

/// Conserved totals before and after a 3D run, with boundary in/out amounts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservationReport3D {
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

impl ConservationReport3D {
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

impl fmt::Display for ConservationReport3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "3d conservation report\n  {}\n  {}",
            self.mass_line(),
            self.energy_line()
        )
    }
}

fn relative(drift: f64, initial: f64, net: f64) -> f64 {
    let scale = initial.abs().max(net.abs()).max(f64::MIN_POSITIVE);
    drift.abs() / scale
}

/// Summary of a [`Sphere3D`] run.
#[derive(Clone, Debug)]
pub struct SphereRunReport3D {
    /// Number of time steps taken.
    pub steps: usize,
    /// Simulated time in seconds.
    pub simulated_time: f64,
    /// Largest local CFL number observed.
    pub max_courant: f64,
    /// Conservation accounting over the run.
    pub conservation: ConservationReport3D,
}

impl fmt::Display for SphereRunReport3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "hot sphere (3d): {} steps, {:.3} s, max CFL {:.3}",
            self.steps, self.simulated_time, self.max_courant
        )?;
        write!(f, "{}", self.conservation)
    }
}

/// The blueprint's hot steel sphere in a tank, lifted to a 2 m cube.
///
/// It mirrors [`crate::case::HotSphereCase`]: the same materials, the same
/// 5 cm sphere at 600 K in 293.15 K water, and the same conduction-only model
/// (buoyancy off). With `nz = 1` and adiabatic `z` walls the problem is
/// effectively two-dimensional, so it can be compared directly against the 2D
/// reference.
#[derive(Clone, Debug)]
pub struct Sphere3D {
    grid: Grid3D,
    sphere: Region3D,
    water: Material,
    steel: Material,
    temperature: Scalar3D,
    capacity: HeatCapacity3D,
    conductivity: Scalar3D,
    time: f64,
}

impl Sphere3D {
    /// Builds the case with `nx * ny * nz` cells over the 2 m cube.
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] for a degenerate grid.
    pub fn new(nx: usize, ny: usize, nz: usize) -> Result<Self, GridError> {
        let grid = Grid3D::new(
            0.0,
            0.0,
            0.0,
            TANK_EXTENT,
            TANK_EXTENT,
            TANK_EXTENT,
            nx,
            ny,
            nz,
        )?;
        let sphere = Region3D::sphere(&grid, SPHERE_CENTRE_3D, SPHERE_RADIUS);
        let water = Material::water();
        let steel = Material::steel();

        let mut temperature = Scalar3D::constant(grid.clone(), Location3D::Cell, WATER_TEMPERATURE);
        for (i, j, k) in sphere.cells() {
            temperature.set_value(i, j, k, SPHERE_TEMPERATURE);
        }

        let mut capacity = HeatCapacity3D::zeroed(&grid);
        capacity.assign(&sphere, &steel);
        capacity.assign(&sphere.complement(), &water);

        let mut conductivity = Scalar3D::cell(grid.clone());
        for (i, j, k) in sphere.complement().cells() {
            conductivity.set_value(i, j, k, water.conductivity());
        }
        for (i, j, k) in sphere.cells() {
            conductivity.set_value(i, j, k, steel.conductivity());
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

    /// The reference slab: the 2D 2 cm grid with a single cell through the
    /// tank depth.
    pub fn standard() -> Self {
        Self::new(100, 100, 1).expect("the reference 3D hot-sphere grid is valid")
    }

    /// The grid the case is discretised on.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// Cells occupied by the steel sphere.
    pub fn sphere(&self) -> &Region3D {
        &self.sphere
    }

    /// Cells occupied by water.
    pub fn fluid(&self) -> Region3D {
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
    pub fn temperature(&self) -> &Scalar3D {
        &self.temperature
    }

    /// Per-cell volumetric heat capacity.
    pub fn heat_capacity(&self) -> &HeatCapacity3D {
        &self.capacity
    }

    /// Simulated time in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Per-cell thermal diffusivity `k / (rho cp)` in m²/s.
    pub fn diffusivity(&self) -> Scalar3D {
        let mut alpha = Scalar3D::cell(self.grid.clone());
        for (i, j, k) in self.grid.iter_cells() {
            let value = self.conductivity.value(i as isize, j as isize, k as isize)
                / self.capacity.at(i as isize, j as isize, k as isize);
            alpha.set_value(i, j, k, value);
        }
        alpha
    }

    /// Transport model: no velocity (buoyancy off), conduction only.
    pub fn model(&self) -> AdvectionDiffusion3D {
        let mut velocity = FaceVector3D::zero(&self.grid);
        velocity.set_bounds(Bounds3D::neumann());
        AdvectionDiffusion3D::from_fields(velocity, self.diffusivity())
            .with_capacity(self.capacity.field().clone())
            .with_bounds(Bounds3D::neumann())
    }

    /// Mean temperature over `region`.
    pub fn mean_temperature(&self, region: &Region3D) -> f64 {
        let count = region.count();
        if count == 0 {
            return f64::NAN;
        }
        let mut total = KahanSum::new();
        for (i, j, k) in region.cells() {
            total.add(self.temperature.value(i as isize, j as isize, k as isize));
        }
        total.value() / count as f64
    }

    /// Advances the case by one step controlled by `cfl`.
    pub fn step(&mut self, cfl: &CflControl3D, dt_requested: f64) -> Result<f64, StepError> {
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
        cfl: &CflControl3D,
        dt_requested: f64,
    ) -> Result<SphereRunReport3D, StepError> {
        let model = self.model();
        let mut ledger = ConservationLedger3D::new();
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
        Ok(SphereRunReport3D {
            steps,
            simulated_time: self.time,
            max_courant,
            conservation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{AdvectionDiffusion3D, CflControl3D, Sphere3D, TimeScheme};
    use crate::field3d::Scalar3D;
    use crate::grid3d::{Bounds3D, Grid3D, Location3D};

    #[test]
    fn a_tiny_acceleration_leaves_the_velocity_limit() {
        let grid = Grid3D::cube(1.0, 12).unwrap();
        let model = AdvectionDiffusion3D::uniform(&grid, [0.7, 0.0, 0.0], 0.0);
        let control = CflControl3D::new(0.5);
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
    fn diffusion_never_increases_the_average() {
        let grid = Grid3D::cube(1.0, 12).unwrap();
        let mut field = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
        field.set_bounds(Bounds3D::dirichlet(0.0));
        let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], 0.01);
        let step = field.advance(&model, 0.0005).unwrap();
        assert!(step.state.max_abs() <= 1.0 + 1e-14);
        assert!(step.state.value(0, 0, 0) < 1.0);
    }

    #[test]
    fn heun_and_euler_are_both_flux_conservative() {
        let grid = Grid3D::cube(1.0, 12).unwrap();
        let field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
            (-((x - 0.3) * (x - 0.3) + (y - 0.7) * (y - 0.7) + (z - 0.5) * (z - 0.5)) / 0.01).exp()
        });
        for time in [TimeScheme::Euler, TimeScheme::Heun] {
            let mut model = AdvectionDiffusion3D::uniform(&grid, [0.2, -0.1, 0.05], 0.0);
            model.time = time;
            let step = field.advance(&model, 0.002).unwrap();
            let before = field.volume_integral();
            let after = step.state.volume_integral();
            let balance = step.fluxes.boundary_balance(&grid, 0.002);
            let explained = before - balance.outflow + balance.inflow;
            assert!((explained - after).abs() <= 1e-12 * before.abs().max(1.0));
        }
    }

    #[test]
    fn cfl_limit_binds_the_three_axis_diffusion_rate() {
        let grid = Grid3D::cube(1.0, 10).unwrap();
        let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], 1.0e-3);
        let control = CflControl3D::new(0.5);
        let limit = control.stable_dt(&model).unwrap();
        let h = grid.dx();
        let expected = 0.5 / (2.0 * 1.0e-3 * 3.0 / (h * h));
        assert!((limit - expected).abs() < 1e-9 * expected);
        assert!(control.clamp_dt(1.0e9, &model).unwrap() <= limit);
        assert!(control.clamp_dt(0.0, &model).is_err());
    }

    #[test]
    fn reference_sphere_matches_the_2d_problem() {
        let case = Sphere3D::standard();
        assert_eq!(case.sphere().count(), 16);
        assert!((case.grid().dz() - 2.0).abs() < 1e-15);
        assert!((case.mean_temperature(case.sphere()) - 600.0).abs() < 1e-12);
        let alpha = case.diffusivity();
        let (i, j, k) = case.sphere().cells().next().unwrap();
        assert!(
            (alpha.value(i as isize, j as isize, k as isize) - case.steel().thermal_diffusivity())
                .abs()
                < 1e-18
        );
    }
}
