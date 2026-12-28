//! The three-dimensional twin of the merged `physis-discir` MAC flow solver.
//!
//! `crates/physis-discir/src/flow/` projects a staggered 2D velocity onto the
//! divergence-free space with a Chorin split: an explicit momentum predictor
//! followed by a Poisson solve for the pressure potential. This module carries
//! the same layout and projection to the `Grid3D` lattice MPM already uses, so
//! a body can exchange momentum with a flow discretised on exactly the grid it
//! scatters to.
//!
//! The layout is the periodic MAC lattice: `u` lives on `x` faces, `v` on `y`
//! faces and `w` on `z` faces, each stored as `nx * ny * nz` samples with the
//! wrapping face `i = n` folded onto `i = 0`. The pressure lives at cell
//! centres. With spacing `h`, one cell is
//!
//! ```text
//! div v = (u₊ - u)/dx + (v₊ - v)/dy + (w₊ - w)/dz
//! grad φ = (φ - φ₋)/h        (on the matching face)
//! ```
//!
//! and the projection `v ← v* - dt ∇φ` with `-∇²φ = div v* / dt` removes the
//! divergence to the tolerance of a Jacobi-preconditioned conjugate-gradient
//! solve. A periodic domain has no boundary momentum flux and the gradient sum
//! telescopes to zero, so the projection moves no net momentum. Optional
//! explicit viscous diffusion uses the same three-point stencil; it is
//! conservative for the same reason.
//!
//! This is the creeping-flow (`Re ≪ 1`) reference path: advection is dropped
//! because the coupled body's Reynolds number is far below one, and the
//! unsteady term is the only inertia kept. It is deliberately small: the job
//! of this crate is the particle/grid exchange, not a production CFD solver.

use std::fmt;

use physis_discir::Grid3D;

/// Physical and numerical settings for a [`Flow3D`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flow3DConfig {
    /// Fluid density `ρ` in kg/m³.
    pub density: f64,
    /// Dynamic viscosity `μ` in Pa·s.
    pub dynamic_viscosity: f64,
    /// Relative tolerance of the pressure Poisson solve.
    pub pressure_tolerance: f64,
    /// Cap on conjugate-gradient iterations.
    pub pressure_max_iterations: usize,
}

impl Flow3DConfig {
    /// Water-like defaults for a fluid of dynamic viscosity `mu`.
    pub fn new(mu: f64) -> Self {
        Self {
            density: 1000.0,
            dynamic_viscosity: mu,
            pressure_tolerance: 1.0e-12,
            pressure_max_iterations: 2000,
        }
    }
}

/// Why a flow operation could not be carried out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Flow3DError {
    /// The density was not positive and finite.
    InvalidDensity,
    /// The viscosity was negative or not finite.
    InvalidViscosity,
    /// The pressure solver tolerance was not positive and finite.
    InvalidPressureTolerance,
    /// `dt` was zero, negative or not finite.
    InvalidDt,
    /// `dt` exceeded the anisotropic explicit viscous diffusion CFL bound.
    CflViolated {
        /// Requested time step.
        dt: f64,
        /// Largest stable time step for explicit diffusion.
        max_dt: f64,
    },
    /// The pressure solve did not reach its tolerance.
    PressureFailed {
        /// Iterations taken before giving up.
        iterations: usize,
        /// Relative residual reached.
        residual: f64,
    },
}

impl fmt::Display for Flow3DError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Flow3DError::InvalidDensity => {
                write!(f, "density must be positive and finite")
            }
            Flow3DError::InvalidViscosity => {
                write!(f, "dynamic viscosity must be non-negative and finite")
            }
            Flow3DError::InvalidPressureTolerance => {
                write!(f, "pressure tolerance must be positive and finite")
            }
            Flow3DError::InvalidDt => write!(f, "time step must be positive and finite"),
            Flow3DError::CflViolated { dt, max_dt } => {
                write!(
                    f,
                    "explicit viscous CFL violated: dt={dt:e} > max_dt={max_dt:e}"
                )
            }
            Flow3DError::PressureFailed {
                iterations,
                residual,
            } => write!(
                f,
                "pressure solve stopped after {iterations} iterations at relative residual {residual:e}"
            ),
        }
    }
}

impl std::error::Error for Flow3DError {}

/// Diagnostics from one [`Flow3D::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flow3DStep {
    /// Largest `|div v|` over the cells after the projection.
    pub max_divergence: f64,
    /// Conjugate-gradient iterations used by the projection.
    pub pressure_iterations: usize,
    /// Relative residual the projection reached.
    pub pressure_residual: f64,
    /// Largest face speed in m/s after the step.
    pub max_speed: f64,
    /// Total fluid momentum after the step.
    pub momentum: [f64; 3],
}

/// A staggered incompressible flow on a periodic `Grid3D`.
#[derive(Clone, Debug, PartialEq)]
pub struct Flow3D {
    grid: Grid3D,
    config: Flow3DConfig,
    /// `x`-face velocity, `nx * ny * nz`, wrapping in `i`.
    u: Vec<f64>,
    /// `y`-face velocity, wrapping in `j`.
    v: Vec<f64>,
    /// `z`-face velocity, wrapping in `k`.
    w: Vec<f64>,
    /// Kinematic pressure potential `φ = p / ρ`.
    pressure: Vec<f64>,
    time: f64,
    steps: usize,
}

impl Flow3D {
    /// Builds a fluid at rest on `grid`.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive density or a negative viscosity.
    pub fn new(grid: Grid3D, config: Flow3DConfig) -> Result<Self, Flow3DError> {
        if !config.density.is_finite() || config.density <= 0.0 {
            return Err(Flow3DError::InvalidDensity);
        }
        if !config.dynamic_viscosity.is_finite() || config.dynamic_viscosity < 0.0 {
            return Err(Flow3DError::InvalidViscosity);
        }
        if !config.pressure_tolerance.is_finite() || config.pressure_tolerance <= 0.0 {
            return Err(Flow3DError::InvalidPressureTolerance);
        }
        let cells = grid.cell_count();
        Ok(Self {
            grid,
            config,
            u: vec![0.0; cells],
            v: vec![0.0; cells],
            w: vec![0.0; cells],
            pressure: vec![0.0; cells],
            time: 0.0,
            steps: 0,
        })
    }

    /// The lattice the flow is discretised on.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// The active configuration.
    pub fn config(&self) -> &Flow3DConfig {
        &self.config
    }

    /// Simulated time (s).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps taken.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Kinematic viscosity `ν = μ / ρ` in m²/s.
    pub fn kinematic_viscosity(&self) -> f64 {
        self.config.dynamic_viscosity / self.config.density
    }

    /// Fluid momentum `∫ ρ v dV` in kg·m/s.
    ///
    /// On the periodic MAC lattice the `n` wrapping faces each represent one
    /// distinct face, so the plain face sum is exactly the cell integral
    /// (the interior-face halves telescope).
    pub fn momentum(&self) -> [f64; 3] {
        let weight = self.config.density * self.grid.volume();
        [
            weight * self.u.iter().sum::<f64>(),
            weight * self.v.iter().sum::<f64>(),
            weight * self.w.iter().sum::<f64>(),
        ]
    }

    /// Largest face speed in the domain.
    pub fn max_speed(&self) -> f64 {
        self.u
            .iter()
            .chain(&self.v)
            .chain(&self.w)
            .fold(0.0_f64, |largest, speed| largest.max(speed.abs()))
    }

    /// Face velocity interpolated to a point.
    ///
    /// Each component is interpolated trilinearly from its own staggered
    /// faces with periodic wrapping, the lowest-order consistent choice for
    /// the MAC layout.
    pub fn velocity_at(&self, position: [f64; 3]) -> [f64; 3] {
        let stencil = face_stencil(&self.grid, position);
        [
            gather(&self.u, &stencil.x, &stencil.xw),
            gather(&self.v, &stencil.y, &stencil.yw),
            gather(&self.w, &stencil.z, &stencil.zw),
        ]
    }

    /// Adds a momentum impulse `Δp` (kg·m/s) at a point.
    ///
    /// The impulse is spread to the staggered faces with the transpose of the
    /// interpolation used by [`Flow3D::velocity_at`], so the fluid momentum
    /// changes by exactly `Δp` up to round-off.
    pub fn add_impulse(&mut self, position: [f64; 3], impulse: [f64; 3]) {
        let stencil = face_stencil(&self.grid, position);
        let scale = 1.0 / (self.config.density * self.grid.volume());
        scatter(&mut self.u, &stencil.x, &stencil.xw, scale * impulse[0]);
        scatter(&mut self.v, &stencil.y, &stencil.yw, scale * impulse[1]);
        scatter(&mut self.w, &stencil.z, &stencil.zw, scale * impulse[2]);
    }

    /// Adds one step's viscous diffusion and removes the divergence.
    ///
    /// The diffusion is explicit, so `dt` must not exceed `h² / (6ν)`; the
    /// coupled tests stay well inside that bound.
    ///
    /// # Errors
    ///
    /// Returns [`Flow3DError::InvalidDt`] for a non-positive step,
    /// [`Flow3DError::CflViolated`] when `dt` exceeds the anisotropic explicit
    /// viscous stability limit, and [`Flow3DError::PressureFailed`] if the
    /// projection fails to reach its tolerance.
    pub fn advance(&mut self, dt: f64) -> Result<Flow3DStep, Flow3DError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Flow3DError::InvalidDt);
        }
        let nu = self.kinematic_viscosity();
        if self.config.dynamic_viscosity > 0.0 {
            let inv_h2 = 1.0 / (self.grid.dx() * self.grid.dx())
                + 1.0 / (self.grid.dy() * self.grid.dy())
                + 1.0 / (self.grid.dz() * self.grid.dz());
            let cfl = 2.0 * nu * dt * inv_h2;
            if !cfl.is_finite() || cfl > 1.0 {
                let max_dt = 1.0 / (2.0 * nu * inv_h2);
                return Err(Flow3DError::CflViolated { dt, max_dt });
            }
        }
        let saved_u = self.u.clone();
        let saved_v = self.v.clone();
        let saved_w = self.w.clone();
        if self.config.dynamic_viscosity > 0.0 {
            self.diffuse(dt, nu);
        }
        let projection = match self.project(dt) {
            Ok(projection) => projection,
            Err(err) => {
                self.u = saved_u;
                self.v = saved_v;
                self.w = saved_w;
                return Err(err);
            }
        };
        if !projection.residual.is_finite() || projection.residual > self.config.pressure_tolerance
        {
            self.u = saved_u;
            self.v = saved_v;
            self.w = saved_w;
            return Err(Flow3DError::PressureFailed {
                iterations: projection.iterations,
                residual: projection.residual,
            });
        }
        self.time += dt;
        self.steps += 1;
        let divergence = self.max_divergence();
        Ok(Flow3DStep {
            max_divergence: divergence,
            pressure_iterations: projection.iterations,
            pressure_residual: projection.residual,
            max_speed: self.max_speed(),
            momentum: self.momentum(),
        })
    }

    /// Largest `|div v|` at cell centres.
    pub fn max_divergence(&self) -> f64 {
        let (nx, ny) = (self.grid.nx(), self.grid.ny());
        let mut largest: f64 = 0.0;
        for k in 0..self.grid.nz() {
            for j in 0..ny {
                for i in 0..nx {
                    let (ip, jp, kp) = ((i + 1) % nx, (j + 1) % ny, (k + 1) % self.grid.nz());
                    let cell = i + nx * (j + ny * k);
                    let div = (self.u[ip + nx * (j + ny * k)] - self.u[cell]) / self.grid.dx()
                        + (self.v[i + nx * (jp + ny * k)] - self.v[cell]) / self.grid.dy()
                        + (self.w[i + nx * (j + ny * kp)] - self.w[cell]) / self.grid.dz();
                    largest = largest.max(div.abs());
                }
            }
        }
        largest
    }

    fn diffuse(&mut self, dt: f64, nu: f64) {
        let (nx, ny, nz) = (self.grid.nx(), self.grid.ny(), self.grid.nz());
        let (a, b, c) = (
            nu * dt / (self.grid.dx() * self.grid.dx()),
            nu * dt / (self.grid.dy() * self.grid.dy()),
            nu * dt / (self.grid.dz() * self.grid.dz()),
        );
        let u = self.u.clone();
        let v = self.v.clone();
        let w = self.w.clone();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cell = i + nx * (j + ny * k);
                    let (im, ip) = ((i + nx - 1) % nx, (i + 1) % nx);
                    let (jm, jp) = ((j + ny - 1) % ny, (j + 1) % ny);
                    let (km, kp) = ((k + nz - 1) % nz, (k + 1) % nz);
                    self.u[cell] = u[cell]
                        + a * (u[im + nx * (j + ny * k)] - 2.0 * u[cell]
                            + u[ip + nx * (j + ny * k)])
                        + b * (u[i + nx * (jm + ny * k)] - 2.0 * u[cell]
                            + u[i + nx * (jp + ny * k)])
                        + c * (u[i + nx * (j + ny * km)] - 2.0 * u[cell]
                            + u[i + nx * (j + ny * kp)]);
                    self.v[cell] = v[cell]
                        + a * (v[im + nx * (j + ny * k)] - 2.0 * v[cell]
                            + v[ip + nx * (j + ny * k)])
                        + b * (v[i + nx * (jm + ny * k)] - 2.0 * v[cell]
                            + v[i + nx * (jp + ny * k)])
                        + c * (v[i + nx * (j + ny * km)] - 2.0 * v[cell]
                            + v[i + nx * (j + ny * kp)]);
                    self.w[cell] = w[cell]
                        + a * (w[im + nx * (j + ny * k)] - 2.0 * w[cell]
                            + w[ip + nx * (j + ny * k)])
                        + b * (w[i + nx * (jm + ny * k)] - 2.0 * w[cell]
                            + w[i + nx * (jp + ny * k)])
                        + c * (w[i + nx * (j + ny * km)] - 2.0 * w[cell]
                            + w[i + nx * (j + ny * kp)]);
                }
            }
        }
    }

    fn project(&mut self, dt: f64) -> Result<Projection, Flow3DError> {
        let (nx, ny, nz) = (self.grid.nx(), self.grid.ny(), self.grid.nz());
        let cells = nx * ny * nz;
        let (idx2, idy2, idz2) = (
            1.0 / (self.grid.dx() * self.grid.dx()),
            1.0 / (self.grid.dy() * self.grid.dy()),
            1.0 / (self.grid.dz() * self.grid.dz()),
        );
        let diagonal = 2.0 * (idx2 + idy2 + idz2);

        let mut rhs = vec![0.0; cells];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (ip, jp, kp) = ((i + 1) % nx, (j + 1) % ny, (k + 1) % nz);
                    let cell = i + nx * (j + ny * k);
                    let div = (self.u[ip + nx * (j + ny * k)] - self.u[cell]) / self.grid.dx()
                        + (self.v[i + nx * (jp + ny * k)] - self.v[cell]) / self.grid.dy()
                        + (self.w[i + nx * (j + ny * kp)] - self.w[cell]) / self.grid.dz();
                    rhs[cell] = -div / dt;
                }
            }
        }
        let mean = rhs.iter().sum::<f64>() / cells as f64;
        for value in &mut rhs {
            *value -= mean;
        }

        let apply = |input: &[f64], out: &mut [f64]| {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cell = i + nx * (j + ny * k);
                        let (im, ip) = ((i + nx - 1) % nx, (i + 1) % nx);
                        let (jm, jp) = ((j + ny - 1) % ny, (j + 1) % ny);
                        let (km, kp) = ((k + nz - 1) % nz, (k + 1) % nz);
                        out[cell] = diagonal * input[cell]
                            - idx2
                                * (input[im + nx * (j + ny * k)] + input[ip + nx * (j + ny * k)])
                            - idy2
                                * (input[i + nx * (jm + ny * k)] + input[i + nx * (jp + ny * k)])
                            - idz2
                                * (input[i + nx * (j + ny * km)] + input[i + nx * (j + ny * kp)]);
                    }
                }
            }
        };

        // Warm start from the previous potential, with the gauge removed.
        let mut x = self.pressure.clone();
        let x_mean = x.iter().sum::<f64>() / cells as f64;
        for value in &mut x {
            *value -= x_mean;
        }
        let mut ax = vec![0.0; cells];
        apply(&x, &mut ax);
        let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, ax)| b - ax).collect();
        let mut z: Vec<f64> = r.iter().map(|value| value / diagonal).collect();
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let mut ap = vec![0.0; cells];
        let rhs_norm = dot(&rhs, &rhs).sqrt().max(f64::MIN_POSITIVE);
        let mut iterations = 0usize;
        let mut residual = dot(&r, &r).sqrt() / rhs_norm;
        let tolerance = self.config.pressure_tolerance;
        while residual.is_finite()
            && residual > tolerance
            && iterations < self.config.pressure_max_iterations
        {
            apply(&p, &mut ap);
            let curvature = dot(&p, &ap);
            if !curvature.is_finite() || curvature <= 0.0 || !rz.is_finite() || rz <= 0.0 {
                break;
            }
            let alpha = rz / curvature;
            for cell in 0..cells {
                x[cell] += alpha * p[cell];
                r[cell] -= alpha * ap[cell];
            }
            z = r.iter().map(|value| value / diagonal).collect();
            let rz_next = dot(&r, &z);
            residual = dot(&r, &r).sqrt() / rhs_norm;
            iterations += 1;
            if residual <= tolerance {
                // Confirm with the true residual `rhs - A x`.
                apply(&x, &mut ax);
                let exact = (0..cells)
                    .map(|cell| (rhs[cell] - ax[cell]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / rhs_norm;
                residual = exact;
                if exact <= tolerance {
                    break;
                }
                r = rhs.iter().zip(&ax).map(|(b, ax)| b - ax).collect();
                z = r.iter().map(|value| value / diagonal).collect();
                p = z.clone();
                rz = dot(&r, &z);
                continue;
            }
            let beta = rz_next / rz;
            for cell in 0..cells {
                p[cell] = z[cell] + beta * p[cell];
            }
            rz = rz_next;
        }

        if !residual.is_finite() || residual > tolerance {
            return Err(Flow3DError::PressureFailed {
                iterations,
                residual,
            });
        }

        let phi_mean = x.iter().sum::<f64>() / cells as f64;
        for value in &mut x {
            *value -= phi_mean;
        }
        self.pressure = x.clone();

        // v ← v* - dt ∇φ on the staggered faces.
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (im, jm, km) = ((i + nx - 1) % nx, (j + ny - 1) % ny, (k + nz - 1) % nz);
                    let cell = i + nx * (j + ny * k);
                    let gradient = [
                        (x[cell] - x[im + nx * (j + ny * k)]) / self.grid.dx(),
                        (x[cell] - x[i + nx * (jm + ny * k)]) / self.grid.dy(),
                        (x[cell] - x[i + nx * (j + ny * km)]) / self.grid.dz(),
                    ];
                    self.u[cell] -= dt * gradient[0];
                    self.v[cell] -= dt * gradient[1];
                    self.w[cell] -= dt * gradient[2];
                }
            }
        }
        Ok(Projection {
            iterations,
            residual,
        })
    }
}

struct Projection {
    iterations: usize,
    residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = crate::sum::Kahan::new();
    for (x, y) in a.iter().zip(b) {
        sum.add(x * y);
    }
    sum.value()
}

/// Per-component trilinear stencils from the three staggered face families.
#[derive(Clone, Copy, Debug)]
struct FaceStencil {
    x: [usize; 8],
    xw: [f64; 8],
    y: [usize; 8],
    yw: [f64; 8],
    z: [usize; 8],
    zw: [f64; 8],
}

fn face_stencil(grid: &Grid3D, position: [f64; 3]) -> FaceStencil {
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let origin = grid.origin();
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    // Face coordinates along the component's normal, cell centres across it.
    let x_normal = axis(position[0], origin[0], dx, nx);
    let y_normal = axis(position[1], origin[1], dy, ny);
    let z_normal = axis(position[2], origin[2], dz, nz);
    let x_centre = axis(position[0], origin[0] + 0.5 * dx, dx, nx);
    let y_centre = axis(position[1], origin[1] + 0.5 * dy, dy, ny);
    let z_centre = axis(position[2], origin[2] + 0.5 * dz, dz, nz);
    let mut stencil = FaceStencil {
        x: [0; 8],
        xw: [0.0; 8],
        y: [0; 8],
        yw: [0.0; 8],
        z: [0; 8],
        zw: [0.0; 8],
    };
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                let slot = a + 2 * (b + 2 * c);
                stencil.x[slot] =
                    x_normal.index[a] + nx * (y_centre.index[b] + ny * z_centre.index[c]);
                stencil.xw[slot] = x_normal.weight[a] * y_centre.weight[b] * z_centre.weight[c];
                stencil.y[slot] =
                    x_centre.index[a] + nx * (y_normal.index[b] + ny * z_centre.index[c]);
                stencil.yw[slot] = x_centre.weight[a] * y_normal.weight[b] * z_centre.weight[c];
                stencil.z[slot] =
                    x_centre.index[a] + nx * (y_centre.index[b] + ny * z_normal.index[c]);
                stencil.zw[slot] = x_centre.weight[a] * y_centre.weight[b] * z_normal.weight[c];
            }
        }
    }
    stencil
}

/// Two sampling indices and weights along one axis.
struct Axis {
    index: [usize; 2],
    weight: [f64; 2],
}

fn axis(coordinate: f64, origin: f64, step: f64, count: usize) -> Axis {
    let scaled = (coordinate - origin) / step;
    let base = scaled.floor();
    let fraction = scaled - base;
    let first = (base as isize).rem_euclid(count as isize) as usize;
    let second = (base as isize + 1).rem_euclid(count as isize) as usize;
    Axis {
        index: [first, second],
        weight: [1.0 - fraction, fraction],
    }
}

fn gather(values: &[f64], nodes: &[usize; 8], weights: &[f64; 8]) -> f64 {
    let mut total = 0.0;
    for slot in 0..8 {
        total += weights[slot] * values[nodes[slot]];
    }
    total
}

fn scatter(values: &mut [f64], nodes: &[usize; 8], weights: &[f64; 8], impulse: f64) {
    for slot in 0..8 {
        values[nodes[slot]] += impulse * weights[slot];
    }
}

#[cfg(test)]
mod tests {
    use super::{Flow3D, Flow3DConfig};
    use physis_discir::Grid3D;

    #[test]
    fn projection_removes_divergence() {
        let grid = Grid3D::cube(1.0, 8).unwrap();
        let mut flow = Flow3D::new(grid, Flow3DConfig::new(1.0e-2)).unwrap();
        flow.add_impulse([0.5, 0.5, 0.5], [1.0e-3, 0.0, 0.0]);
        let step = flow.advance(1.0e-3).unwrap();
        assert!(step.max_divergence < 1.0e-9, "{step:?}");
    }

    #[test]
    fn interpolation_and_scattering_are_adjoint() {
        let grid = Grid3D::cube(1.0, 8).unwrap();
        let mut flow = Flow3D::new(grid, Flow3DConfig::new(0.0)).unwrap();
        let position = [0.312, 0.487, 0.655];
        let before = flow.momentum();
        flow.add_impulse(position, [1.0e-4, -2.0e-4, 3.0e-4]);
        let after = flow.momentum();
        assert!((after[0] - before[0] - 1.0e-4).abs() < 1.0e-18);
        assert!((after[1] - before[1] + 2.0e-4).abs() < 1.0e-18);
        assert!((after[2] - before[2] - 3.0e-4).abs() < 1.0e-18);
    }

    #[test]
    fn a_uniform_velocity_is_reproduced_at_a_point() {
        let grid = Grid3D::cube(1.0, 8).unwrap();
        let mut flow = Flow3D::new(grid, Flow3DConfig::new(0.0)).unwrap();
        flow.u.fill(0.3);
        flow.v.fill(-0.2);
        flow.w.fill(0.9);
        for position in [[0.37, 0.61, 0.22], [0.0, 0.0, 0.0], [0.99, 0.51, 0.5]] {
            let sampled = flow.velocity_at(position);
            assert!((sampled[0] - 0.3).abs() < 1.0e-14, "{sampled:?}");
            assert!((sampled[1] + 0.2).abs() < 1.0e-14, "{sampled:?}");
            assert!((sampled[2] - 0.9).abs() < 1.0e-14, "{sampled:?}");
        }
    }

    #[test]
    fn rejects_invalid_tolerance_cfl_and_unconverged_projection() {
        use super::Flow3DError;

        let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 4, 8, 4).unwrap();
        let mut bad_tol = Flow3DConfig::new(1.0);
        bad_tol.pressure_tolerance = f64::NAN;
        assert_eq!(
            Flow3D::new(grid.clone(), bad_tol).err(),
            Some(Flow3DError::InvalidPressureTolerance)
        );
        bad_tol.pressure_tolerance = 0.0;
        assert_eq!(
            Flow3D::new(grid.clone(), bad_tol).err(),
            Some(Flow3DError::InvalidPressureTolerance)
        );

        let mut flow = Flow3D::new(grid.clone(), Flow3DConfig::new(1000.0)).unwrap();
        // nu = 1.0, inv_h2 = 16 + 64 + 16 = 96 -> max_dt = 1 / 192.
        assert!(matches!(
            flow.advance(1.0 / 191.0),
            Err(Flow3DError::CflViolated { .. })
        ));
        assert_eq!(flow.time(), 0.0);
        assert_eq!(flow.steps(), 0);

        let mut strict = Flow3DConfig::new(0.0);
        strict.pressure_max_iterations = 0;
        let mut stalled = Flow3D::new(grid, strict).unwrap();
        stalled.add_impulse([0.5, 0.5, 0.5], [1.0e-3, 0.0, 0.0]);
        let before = stalled.momentum();
        assert!(matches!(
            stalled.advance(1.0e-3),
            Err(Flow3DError::PressureFailed { iterations: 0, .. })
        ));
        assert_eq!(stalled.time(), 0.0);
        assert_eq!(stalled.steps(), 0);
        assert_eq!(stalled.momentum(), before);
    }
}
