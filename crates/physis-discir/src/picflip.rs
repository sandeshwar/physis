//! Two-dimensional PIC/FLIP fluid on a staggered MAC grid (simplified).
//!
//! # Scope and simplified physics
//!
//! This is a deliberately small particle-in-cell / FLIP slice, not a
//! complete incompressible-flow solver:
//!
//! - When projection is enabled (the [`PicFlip2d::new`] default; see
//!   [`PicFlip2d::with_projection`] and
//!   [`PicFlip2d::set_projection_enabled`]), face velocities are
//!   projected to discrete divergence-free form after the grid forces:
//!   a scaled pressure potential `phi` solves the cell-centred Poisson
//!   equation with the standard 5-point Laplacian and homogeneous
//!   Neumann pressure boundary conditions on all four walls (the ghost
//!   pressure equals the boundary-cell pressure, so boundary faces
//!   themselves are unchanged by the correction). Density is taken as
//!   `1` and the factor `dt / rho` is absorbed into `phi` (pressure
//!   units are therefore absorbed into the potential), so the
//!   correction is simply `u -= grad(phi)`. The singular Neumann
//!   system is solved by conjugate gradients on the cell pressures,
//!   applying the operator from the grid dimensions without assembling
//!   a matrix, after subtracting the mean of the right-hand side
//!   (constant-pressure nullspace / zero-mean gauge). The projection
//!   therefore drives the cell divergence to its spatial mean; that
//!   mean is determined by the net flux through the boundary faces
//!   and vanishes for zero-net-flux fields (uniform and vortex fields
//!   in the tests). With projection disabled the grid velocity is not
//!   made divergence-free.
//!   When free-surface mode is enabled (off by default; see
//!   [`PicFlip2d::with_free_surface`] and
//!   [`PicFlip2d::set_free_surface`]) the pressure solve is restricted
//!   to liquid cells (cells containing at least one particle, see
//!   [`PicFlip2d::liquid_cells`]): liquid-liquid faces use the standard
//!   5-point stencil, domain walls keep the homogeneous Neumann
//!   condition, and a liquid cell next to an air cell (a free-surface
//!   cell, [`PicFlip2d::is_free_surface_cell`]) gets a homogeneous
//!   Dirichlet condition `phi = 0` on the shared face. The Dirichlet
//!   face lies half a cell from the liquid cell centre, so the air-side
//!   ghost pressure extrapolated to the ghost cell centre is
//!   `-phi_liquid` (the face average is then `0`): that face
//!   contributes coefficient `2` (not `1`) to the diagonal, no unknown
//!   to the neighbour sum, and a face gradient of `-2*phi_liquid/dx`
//!   (signs set by face orientation) instead of the usual
//!   centre-to-centre difference. Air cells carry no pressure unknown
//!   and air-air faces are not corrected. Unknowns are packed over
//!   liquid cells only and solved by CG with the same tolerance as
//!   the Neumann solve; with any Dirichlet face present the packed
//!   system is non-singular, so no mean subtraction is applied (mean
//!   subtraction is kept only for the fully-liquid Neumann case,
//!   which is then identical to the default operator). With
//!   free-surface mode disabled the pressure path is unchanged.
//! - The only grid forces by default are gravity and explicit
//!   viscosity (velocity diffusion on the staggered faces). There is
//!   no density/pressure equation of state and no solid geometry
//!   other than the rectangular domain walls (see [`PicFlip2d::step`]);
//!   the opt-in two-phase extension below prescribes phase densities
//!   and adds CSF surface tension, but adds no equation of state.
//!   Optional vorticity confinement (off by default,
//!   `vorticity_epsilon = 0`; see
//!   [`PicFlip2d::set_vorticity_confinement`]) adds the Fedkiw et al.
//!   force `f = epsilon * h * (N x omega)` with `h = dx`,
//!   `N = grad|omega| / |grad|omega||` and `omega = (0, 0, omega_z)`,
//!   so `f = epsilon * h * omega * (N_y, -N_x)`: the force points
//!   along `N` rotated by the sign of `omega`, perpendicular to
//!   `grad|omega|`, which feeds energy back into vortices instead of
//!   letting numerical dissipation remove it. It is applied to the
//!   grid velocities after the other grid forces and before the
//!   pressure projection (the projection then removes any divergence
//!   the confinement force introduced).
//! - Optional two-phase density with CSF surface tension (both off
//!   by default; see [`PicFlip2d::set_multiphase`],
//!   [`PicFlip2d::set_phase_densities`] and
//!   [`PicFlip2d::set_surface_tension`]): each particle carries a
//!   [`Phase`] stored in a vector parallel to
//!   [`PicFlip2d::particles`] (so the public [`Particle`] struct is
//!   unchanged; [`PicFlip2d::new`] defaults every particle to
//!   [`Phase::A`]). Phase densities `rho_a`/`rho_b` default to
//!   `1`/`1`. A cell mixture density (used by the projection and
//!   the surface-tension force) is the particle-count-weighted mean
//!   `(n_A*rho_a + n_B*rho_b)/(n_A+n_B)` over its particles, with
//!   empty cells assigned `rho_a` as the reference density. This
//!   differs from the diagnostic [`PicFlip2d::density_field`], which
//!   returns `(n_A*rho_a + n_B*rho_b)/dx^2` (phase density times
//!   unit particle mass per cell volume `dx^2`). With multiphase
//!   enabled the pressure Poisson uses harmonic face densities,
//!   `1/rho_face = (1/rho_L + 1/rho_R)/2`, in the CG operator
//!   `(A p)_c = sum_faces (p_c - p_nbr)/rho_face` (a Dirichlet
//!   liquid-air face contributes `(2/rho_face) p_c` with
//!   `1/rho_face = 1/rho_liquid`), the right-hand side is
//!   `-div*dx^2/dt` for the step length `dt`, and the correction
//!   is `u -= (dt/rho_face) grad(p)` per face, so `p` is a
//!   physical pressure stored by [`PicFlip2d::last_pressure`]. In
//!   the legacy single-phase path that accessor returns the scaled
//!   potential divided by the last step length (reference density
//!   `1`). Surface tension uses the continuum surface force (CSF)
//!   model: the indicator is the phase-A fraction
//!   `phi_A = n_A/(n_A+n_B)` per cell (`0` in empty cells),
//!   smoothed by a 3x3 box blur with edge replication;
//!   `n_hat = grad(phi_A)/|grad(phi_A)|` where
//!   `|grad(phi_A)| > 1e-6` and `0` otherwise (the epsilon
//!   smoothing threshold suppresses curvature where the indicator
//!   gradient vanishes); `kappa = -div(n_hat)` by central
//!   differences; and the force density
//!   `f_st = sigma*kappa*grad(phi_A)` is added to the faces as
//!   `dt*f_st/rho_face` before projection. With the
//!   `kappa = -div(n_hat)` sign convention the force points into
//!   the droplet phase and a static two-dimensional droplet obeys
//!   `p_inside - p_outside = sigma/R` (Young-Laplace, one principal
//!   curvature). Surface tension acts only at A/non-A interfaces;
//!   it requires multiphase (setting a positive `sigma`
//!   auto-enables multiphase; `sigma = 0` disables the force).
//!   Combined with free-surface mode, liquid cells are those
//!   containing particles of either phase and liquid-air faces keep
//!   the homogeneous Dirichlet condition above.
//! - Particles are equal-weight, unit-mass tracers. Density is not
//!   tracked per particle in the scatter, so the particle-to-grid
//!   scatter weights a particle purely by its bilinear stencil
//!   weight, not by a sampled density; phase enters only through
//!   the cell mixture density above.
//!
//! The time step performs, in order: particle-to-grid scatter (PIC
//! transfer), grid forces (including vorticity confinement when
//!   enabled), the divergence-free pressure projection
//! (when enabled), a PIC/FLIP blend of the particle-velocity update,
//! and RK2-midpoint particle advection through the new grid velocity.
//! See [`PicFlip2d::step`] for the exact formulas.
//!
//! # MAC grid layout
//!
//! The domain is `[0, nx*dx] x [0, ny*dx]` with `nx` by `ny` square
//! cells of side `dx`. Cell `(i, j)` (column `i`, row `j`, both
//! zero-based) has centre `((i + 0.5)*dx, (j + 0.5)*dx)`.
//!
//! - `u` holds the x-velocity on the `(nx + 1) * ny` vertical faces.
//!   Face `(i, j)` sits at `(i*dx, (j + 0.5)*dx)` and is stored at
//!   `u[j * (nx + 1) + i]` (row-major over rows `j`).
//! - `v` holds the y-velocity on the `nx * (ny + 1)` horizontal faces.
//!   Face `(i, j)` sits at `((i + 0.5)*dx, j*dx)` and is stored at
//!   `v[j * nx + i]` (row-major over rows `j`).
//!
//! [`PicFlip2d::sample_velocity`] bilinearly interpolates each staggered
//! face array at the query point, clamping the point to the domain and
//! the face-index coordinates to the available faces, so samples never
//! extrapolate outside the grid.

use std::error::Error;
use std::fmt;

/// A single fluid particle: a position and a velocity in the domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    /// Position `[x, y]` in grid units (same length unit as `dx`).
    pub position: [f64; 2],
    /// Velocity `[vx, vy]`.
    pub velocity: [f64; 2],
}

/// Material phase of a particle in the opt-in two-phase extension
/// (see the module documentation and
/// [`PicFlip2d::set_particle_phases`]). Stored in a vector parallel
/// to [`PicFlip2d::particles`], not inside [`Particle`], so existing
/// struct-literal constructions of `Particle` are unaffected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Phase {
    /// Default phase assigned by [`PicFlip2d::new`] to every particle.
    #[default]
    A,
    /// Second phase (e.g. the droplet / lower-layer phase in tests).
    B,
}

/// Errors returned by [`PicFlip2d::new`].
#[derive(Debug, Clone, PartialEq)]
pub enum PicFlipError {
    /// An input (grid size, spacing, blend factor, or particle state)
    /// failed validation; the payload describes the violation.
    InvalidInput(String),
}

impl fmt::Display for PicFlipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "invalid PIC/FLIP input: {message}"),
        }
    }
}

impl Error for PicFlipError {}

/// 2D PIC/FLIP state on a staggered MAC grid.
///
/// See the module documentation for the face layout and the simplified
/// physics. Construct with [`PicFlip2d::new`], then set
/// [`gravity`](PicFlip2d::gravity) and [`viscosity`](PicFlip2d::viscosity)
/// (both default to zero); pressure projection is enabled by default
/// (see [`projection_enabled`](PicFlip2d::projection_enabled)).
/// Call [`PicFlip2d::step`] repeatedly to advance.
#[derive(Debug, Clone)]
pub struct PicFlip2d {
    /// Number of cells in x. The domain width is `nx * dx`.
    pub nx: usize,
    /// Number of cells in y. The domain height is `ny * dx`.
    pub ny: usize,
    /// Cell side length (uniform in both directions).
    pub dx: f64,
    /// Fluid particles (equal weight, unit mass).
    pub particles: Vec<Particle>,
    /// X-face velocities, length `(nx + 1) * ny`, row-major as
    /// `u[j * (nx + 1) + i]` for face `(i, j)` at `(i*dx, (j+0.5)*dx)`.
    pub u: Vec<f64>,
    /// Y-face velocities, length `nx * (ny + 1)`, row-major as
    /// `v[j * nx + i]` for face `(i, j)` at `((i+0.5)*dx, j*dx)`.
    pub v: Vec<f64>,
    /// FLIP blend factor in `[0, 1]`: `0` is pure PIC (particles take
    /// the interpolated grid velocity), `1` is pure FLIP (particles
    /// keep their velocity plus the interpolated grid-velocity change),
    /// and values in between blend the two updates linearly.
    pub flip_alpha: f64,
    /// Gravitational acceleration `[gx, gy]` applied to grid faces.
    pub gravity: [f64; 2],
    /// Kinematic viscosity `nu >= 0` for the explicit grid diffusion
    /// in [`PicFlip2d::step`]; `0` disables diffusion.
    pub viscosity: f64,
    /// Whether [`PicFlip2d::step`] projects the face velocities to
    /// divergence-free form after the grid forces (see the module
    /// documentation). Defaults to `true` in [`PicFlip2d::new`]; use
    /// [`PicFlip2d::with_projection`] to construct with it off, or
    /// [`PicFlip2d::set_projection_enabled`] to toggle it.
    pub projection_enabled: bool,
    /// Whether the pressure projection uses a free surface: liquid
    /// cells are those containing at least one particle (see
    /// [`PicFlip2d::liquid_cells`]) and liquid-air faces carry the
    /// homogeneous Dirichlet `phi = 0` condition described in the
    /// module documentation, instead of solving over every cell with
    /// Neumann walls only. Defaults to `false` in [`PicFlip2d::new`]
    /// (the original all-cell Neumann projection, unchanged); use
    /// [`PicFlip2d::with_free_surface`] to construct with it on, or
    /// [`PicFlip2d::set_free_surface`] to toggle it. It only takes
    /// effect together with projection
    /// ([`projection_enabled`](PicFlip2d::projection_enabled)).
    pub free_surface: bool,
    /// Vorticity-confinement strength `epsilon >= 0` (Fedkiw et al.)
    /// applied in [`PicFlip2d::step`] after the grid forces and
    /// before the pressure projection (see the module documentation).
    /// `0` (the default in [`PicFlip2d::new`]) disables confinement
    /// exactly; non-finite or negative values also disable it in
    /// [`PicFlip2d::step`]. Use
    /// [`PicFlip2d::set_vorticity_confinement`] to set it.
    pub vorticity_epsilon: f64,
    /// Whether the variable-density two-phase projection (and, with
    /// a positive surface tension, the CSF force) is active. Defaults
    /// to `false` in [`PicFlip2d::new`] (the original unit-density
    /// projection, unchanged); use [`PicFlip2d::set_multiphase`] to
    /// toggle it. Setting a positive surface tension via
    /// [`PicFlip2d::set_surface_tension`] auto-enables it.
    pub multiphase: bool,
    /// CSF surface-tension coefficient `sigma`. `0` (the default)
    /// disables surface tension exactly; non-finite or negative
    /// values also disable it in [`PicFlip2d::step`]. Use
    /// [`PicFlip2d::set_surface_tension`] to set it.
    pub surface_tension: f64,
    /// Per-particle phase, parallel to `particles` and kept the
    /// same length by the setters; a shorter vector (possible by
    /// mutating the public `particles` field directly) reads
    /// missing entries as [`Phase::A`]. Set via
    /// [`PicFlip2d::set_particle_phases`].
    phases: Vec<Phase>,
    /// Phase-A density `rho_a > 0` (default `1`), also the
    /// reference density assigned to empty cells. Set via
    /// [`PicFlip2d::set_phase_densities`].
    rho_a: f64,
    /// Phase-B density `rho_b > 0` (default `1`). Set via
    /// [`PicFlip2d::set_phase_densities`].
    rho_b: f64,
    /// Cell pressures from the most recent projection (physical
    /// pressure in multiphase mode; scaled potential divided by
    /// `dt` in the legacy path), length `nx * ny`, with air cells
    /// `0` in free-surface mode. Zeros until the first projection.
    /// See [`PicFlip2d::last_pressure`].
    last_pressure: Vec<f64>,
    /// Step length of the most recent [`PicFlip2d::step`] call,
    /// used to scale the variable-density projection when
    /// [`PicFlip2d::project_incompressible`] is called directly;
    /// `1.0` until the first step.
    projection_dt: f64,
}

/// Clamp `x` into `[lo, hi]`, mapping NaN to `lo`. Infinities clamp to
/// the nearer bound through the ordinary comparisons.
fn clamp_finite(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() || x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Bilinear stencil on one axis of length `n`: returns the lower index,
/// the upper index, and the fractional weight of the upper index for
/// the face-index coordinate `coord` (already unconstrained). For
/// `n == 1` both indices are `0` and the weight is `0`.
fn interp_axis(coord: f64, n: usize) -> (usize, usize, f64) {
    debug_assert!(n >= 1);
    if n == 1 {
        return (0, 0, 0.0);
    }
    let c = clamp_finite(coord, 0.0, (n - 1) as f64);
    let i0 = c.floor() as usize;
    if i0 >= n - 1 {
        (n - 2, n - 1, 1.0)
    } else {
        (i0, i0 + 1, c - i0 as f64)
    }
}

/// Bilinear sample of a row-major face array of shape `(fw, fh)` at
/// face-index coordinates `(fx, fy)`, clamped to the available faces.
fn sample_array(values: &[f64], fw: usize, fh: usize, fx: f64, fy: f64) -> f64 {
    let (i0, i1, tx) = interp_axis(fx, fw);
    let (j0, j1, ty) = interp_axis(fy, fh);
    let v00 = values[j0 * fw + i0];
    let v10 = values[j0 * fw + i1];
    let v01 = values[j1 * fw + i0];
    let v11 = values[j1 * fw + i1];
    let lower = v00 * (1.0 - tx) + v10 * tx;
    let upper = v01 * (1.0 - tx) + v11 * tx;
    lower * (1.0 - ty) + upper * ty
}

/// Sample staggered arrays `u`/`v` (MAC layout for `nx`/`ny`/`dx`) at
/// point `p`, clamping `p` to the domain first.
fn sample_faces(u: &[f64], v: &[f64], nx: usize, ny: usize, dx: f64, p: [f64; 2]) -> [f64; 2] {
    let x = clamp_finite(p[0], 0.0, nx as f64 * dx);
    let y = clamp_finite(p[1], 0.0, ny as f64 * dx);
    // u faces sit at (i*dx, (j+0.5)*dx): face-index coords (x/dx, y/dx-0.5).
    // v faces sit at ((i+0.5)*dx, j*dx): face-index coords (x/dx-0.5, y/dx).
    let u_val = sample_array(u, nx + 1, ny, x / dx, y / dx - 0.5);
    let v_val = sample_array(v, nx, ny + 1, x / dx - 0.5, y / dx);
    [u_val, v_val]
}

/// Add `value` weighted by the bilinear stencil around face-index
/// coordinates `(fx, fy)` into scatter accumulators `num`/`den`.
fn scatter_add(
    num: &mut [f64],
    den: &mut [f64],
    fw: usize,
    fh: usize,
    fx: f64,
    fy: f64,
    value: f64,
) {
    let (i0, i1, tx) = interp_axis(fx, fw);
    let (j0, j1, ty) = interp_axis(fy, fh);
    for (j, wj) in [(j0, 1.0 - ty), (j1, ty)] {
        for (i, wi) in [(i0, 1.0 - tx), (i1, tx)] {
            let w = wi * wj;
            if w != 0.0 {
                let idx = j * fw + i;
                num[idx] += w * value;
                den[idx] += w;
            }
        }
    }
}

/// One explicit-diffusion pass over a row-major face array with
/// coefficient `r`: `new = old + r * (sum of 4 neighbours - 4*old)`.
/// Neighbours outside the array replicate the edge value (zero-flux
/// boundary on this face array).
fn diffuse_array(values: &mut [f64], fw: usize, fh: usize, r: f64) {
    let src = values.to_vec();
    for j in 0..fh {
        for i in 0..fw {
            let idx = j * fw + i;
            let centre = src[idx];
            let left = if i > 0 { src[idx - 1] } else { centre };
            let right = if i + 1 < fw { src[idx + 1] } else { centre };
            let down = if j > 0 { src[idx - fw] } else { centre };
            let up = if j + 1 < fh { src[idx + fw] } else { centre };
            values[idx] = centre + r * (left + right + down + up - 4.0 * centre);
        }
    }
}

/// Cell divergences ((u_R - u_L) + (v_T - v_B)) / dx for the MAC
/// layout, one value per cell (i, j) at div[j * nx + i]. The face
/// arrays must have the layout lengths (nx + 1) * ny and
/// nx * (ny + 1); callers guard those lengths.
fn cell_divergences(u: &[f64], v: &[f64], nx: usize, ny: usize, dx: f64) -> Vec<f64> {
    let mut divergences = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let u_left = u[j * (nx + 1) + i];
            let u_right = u[j * (nx + 1) + i + 1];
            let v_bottom = v[j * nx + i];
            let v_top = v[(j + 1) * nx + i];
            divergences[j * nx + i] = ((u_right - u_left) + (v_top - v_bottom)) / dx;
        }
    }
    divergences
}

/// Apply the negative Neumann Laplacian over the nx by ny cell array
/// (phi/out row-major, length nx * ny):
/// operator(phi)_cell = deg(cell) * phi_cell - sum(phi_neighbours),
/// where deg counts only existing neighbours. That is exactly the
/// homogeneous-Neumann (ghost pressure equals boundary-cell pressure)
/// 5-point Laplacian scaled by -dx^2: the operator is the grid-graph
/// Laplacian, symmetric positive semi-definite with the constant
/// vector as its nullspace.
fn apply_pressure_operator(phi: &[f64], nx: usize, ny: usize, out: &mut [f64]) {
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            let mut diagonal = 0.0;
            let mut neighbour_sum = 0.0;
            if i > 0 {
                diagonal += 1.0;
                neighbour_sum += phi[idx - 1];
            }
            if i + 1 < nx {
                diagonal += 1.0;
                neighbour_sum += phi[idx + 1];
            }
            if j > 0 {
                diagonal += 1.0;
                neighbour_sum += phi[idx - nx];
            }
            if j + 1 < ny {
                diagonal += 1.0;
                neighbour_sum += phi[idx + nx];
            }
            out[idx] = diagonal * phi[idx] - neighbour_sum;
        }
    }
}

/// Dot product of two equal-length slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solve A phi = rhs for the Neumann pressure operator above by
/// conjugate gradients, without assembling a matrix. The mean of rhs
/// is subtracted first: A is singular (constant nullspace) and its
/// range is the zero-mean subspace, so a zero-mean right-hand side is
/// the consistent system; iterates are kept in the zero-mean gauge.
/// Iteration stops when the residual 2-norm has fallen by a factor
/// 1e-10 relative to the initial right-hand side (an exactly zero
/// right-hand side returns 0 immediately), or after
/// 10 * nx * ny + 100 iterations as a safety bound.
fn solve_pressure_cg(rhs: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let n = rhs.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = rhs.iter().sum::<f64>() / n as f64;
    let mut residual: Vec<f64> = rhs.iter().map(|value| value - mean).collect();
    let mut phi = vec![0.0; n];
    let initial_rs = dot(&residual, &residual);
    if !initial_rs.is_finite() || initial_rs == 0.0 {
        return phi;
    }
    let tolerance_rs = initial_rs * 1e-20;
    let mut direction = residual.clone();
    let mut rs = initial_rs;
    let mut operator_direction = vec![0.0; n];
    let max_iterations = 10 * n + 100;
    for _ in 0..max_iterations {
        apply_pressure_operator(&direction, nx, ny, &mut operator_direction);
        let denom = dot(&direction, &operator_direction);
        if !denom.is_finite() || denom <= 0.0 {
            break;
        }
        let cg_alpha = rs / denom;
        if !cg_alpha.is_finite() {
            break;
        }
        for idx in 0..n {
            phi[idx] += cg_alpha * direction[idx];
            residual[idx] -= cg_alpha * operator_direction[idx];
        }
        // Fix the constant-pressure gauge; A(constant) = 0, so this
        // does not disturb the residual.
        let phi_mean = phi.iter().sum::<f64>() / n as f64;
        for value in &mut phi {
            *value -= phi_mean;
        }
        let rs_new = dot(&residual, &residual);
        if !rs_new.is_finite() || rs_new <= tolerance_rs {
            break;
        }
        let beta = rs_new / rs;
        if !beta.is_finite() {
            break;
        }
        for idx in 0..n {
            direction[idx] = residual[idx] + beta * direction[idx];
        }
        rs = rs_new;
    }
    phi
}

/// Whether cell `idx` (row-major over `nx * ny`) is a free-surface
/// cell in the mask `liquid`: liquid itself with at least one
/// in-domain air neighbour. Out-of-domain neighbours are walls
/// (Neumann), not air, so a liquid cell touching only walls and
/// liquid cells is not a free-surface cell.
fn is_free_surface_cell_in(liquid: &[bool], nx: usize, ny: usize, idx: usize) -> bool {
    if idx >= liquid.len() || !liquid[idx] {
        return false;
    }
    let i = idx % nx;
    let j = idx / nx;
    (i > 0 && !liquid[idx - 1])
        || (i + 1 < nx && !liquid[idx + 1])
        || (j > 0 && !liquid[idx - nx])
        || (j + 1 < ny && !liquid[idx + nx])
}

/// Apply the negative free-surface Laplacian over the packed liquid
/// unknowns (`packed`/`out` packed by `index_of`, row-major cell order):
/// liquid neighbours contribute the standard `-phi_neighbour` off-
/// diagonal; an air neighbour contributes diagonal coefficient `2`
/// and no neighbour term (the Dirichlet ghost centre value is
/// `-phi_cell`, see the module documentation); a wall neighbour
/// contributes nothing (homogeneous Neumann). The result is
/// symmetric (liquid-liquid edges are mutual) and positive definite
/// on any liquid component with at least one air face.
fn apply_free_surface_operator(
    packed: &[f64],
    liquid: &[bool],
    index_of: &[i64],
    nx: usize,
    ny: usize,
    out: &mut [f64],
) {
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            if !liquid[idx] {
                continue;
            }
            let p = index_of[idx] as usize;
            let centre = packed[p];
            let mut diagonal = 0.0;
            let mut neighbour_sum = 0.0;
            let neighbours = [
                if i > 0 { Some(idx - 1) } else { None },
                if i + 1 < nx { Some(idx + 1) } else { None },
                if j > 0 { Some(idx - nx) } else { None },
                if j + 1 < ny { Some(idx + nx) } else { None },
            ];
            for neighbour in neighbours.into_iter().flatten() {
                if liquid[neighbour] {
                    diagonal += 1.0;
                    neighbour_sum += packed[index_of[neighbour] as usize];
                } else {
                    diagonal += 2.0;
                }
            }
            out[p] = diagonal * centre - neighbour_sum;
        }
    }
}

/// Solve the packed free-surface pressure system by conjugate
/// gradients, without assembling a matrix. `has_dirichlet` records
/// whether any liquid cell has an air face, i.e. whether the packed
/// operator is non-singular. Only in the singular case (liquid
/// everywhere: no air cells at all, pure Neumann) is the mean of the
/// right-hand side subtracted and the constant gauge fixed each
/// iteration, exactly as in [`solve_pressure_cg`]; with a Dirichlet
/// face present, subtracting the mean would change the system, so
/// the right-hand side is used as given. Iteration stops at the same
/// 1e-10 relative residual-norm reduction (or after
/// `10 * packed_len + 100` iterations) as the Neumann solver.
fn solve_free_surface_cg(
    rhs: &[f64],
    liquid: &[bool],
    index_of: &[i64],
    nx: usize,
    ny: usize,
    has_dirichlet: bool,
) -> Vec<f64> {
    let n = rhs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut residual: Vec<f64> = if has_dirichlet {
        rhs.to_vec()
    } else {
        let mean = rhs.iter().sum::<f64>() / n as f64;
        rhs.iter().map(|value| value - mean).collect()
    };
    let mut phi = vec![0.0; n];
    let initial_rs = dot(&residual, &residual);
    if !initial_rs.is_finite() || initial_rs == 0.0 {
        return phi;
    }
    let tolerance_rs = initial_rs * 1e-20;
    let mut direction = residual.clone();
    let mut rs = initial_rs;
    let mut operator_direction = vec![0.0; n];
    let max_iterations = 10 * n + 100;
    for _ in 0..max_iterations {
        apply_free_surface_operator(
            &direction,
            liquid,
            index_of,
            nx,
            ny,
            &mut operator_direction,
        );
        let denom = dot(&direction, &operator_direction);
        if !denom.is_finite() || denom <= 0.0 {
            break;
        }
        let cg_alpha = rs / denom;
        if !cg_alpha.is_finite() {
            break;
        }
        for idx in 0..n {
            phi[idx] += cg_alpha * direction[idx];
            residual[idx] -= cg_alpha * operator_direction[idx];
        }
        if !has_dirichlet {
            let phi_mean = phi.iter().sum::<f64>() / n as f64;
            for value in &mut phi {
                *value -= phi_mean;
            }
        }
        let rs_new = dot(&residual, &residual);
        if !rs_new.is_finite() || rs_new <= tolerance_rs {
            break;
        }
        let beta = rs_new / rs;
        if !beta.is_finite() {
            break;
        }
        for idx in 0..n {
            direction[idx] = residual[idx] + beta * direction[idx];
        }
        rs = rs_new;
    }
    phi
}

/// Apply the variable-density negative Neumann Laplacian over the
/// nx by ny cell array: `out_c = sum_faces w_face * (p_c - p_nbr)`
/// over existing neighbours, where `w_face = 1/rho_face` is the
/// harmonic face inverse density stored on the MAC faces (`wx`
/// length `(nx+1)*ny`, `wy` length `nx*(ny+1)`). Wall faces
/// contribute nothing (homogeneous Neumann). The operator is the
/// weighted grid-graph Laplacian, symmetric positive semi-definite
/// with the constant vector as nullspace.
fn apply_pressure_operator_weighted(
    phi: &[f64],
    nx: usize,
    ny: usize,
    wx: &[f64],
    wy: &[f64],
    out: &mut [f64],
) {
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            let centre = phi[idx];
            let mut value = 0.0;
            if i > 0 {
                let w = wx[j * (nx + 1) + i];
                value += w * (centre - phi[idx - 1]);
            }
            if i + 1 < nx {
                let w = wx[j * (nx + 1) + i + 1];
                value += w * (centre - phi[idx + 1]);
            }
            if j > 0 {
                let w = wy[j * nx + i];
                value += w * (centre - phi[idx - nx]);
            }
            if j + 1 < ny {
                let w = wy[(j + 1) * nx + i];
                value += w * (centre - phi[idx + nx]);
            }
            out[idx] = value;
        }
    }
}

/// Apply the variable-density negative free-surface Laplacian over
/// packed liquid unknowns: liquid neighbours contribute
/// `w_face * (p_c - p_nbr)`, an air neighbour contributes
/// `2 * w_face * p_c` (the Dirichlet ghost centre value is
/// `-p_c`, and `w_face = 1/rho_liquid` there), and a wall
/// neighbour contributes nothing. Symmetric; positive definite on
/// any liquid component with at least one air face.
fn apply_free_surface_operator_weighted(
    packed: &[f64],
    liquid: &[bool],
    index_of: &[i64],
    nx: usize,
    ny: usize,
    weights: (&[f64], &[f64]),
    out: &mut [f64],
) {
    let (wx, wy) = weights;
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            if !liquid[idx] {
                continue;
            }
            let p = index_of[idx] as usize;
            let centre = packed[p];
            let mut value = 0.0;
            if i > 0 {
                let w = wx[j * (nx + 1) + i];
                let nbr = idx - 1;
                if liquid[nbr] {
                    value += w * (centre - packed[index_of[nbr] as usize]);
                } else {
                    value += 2.0 * w * centre;
                }
            }
            if i + 1 < nx {
                let w = wx[j * (nx + 1) + i + 1];
                let nbr = idx + 1;
                if liquid[nbr] {
                    value += w * (centre - packed[index_of[nbr] as usize]);
                } else {
                    value += 2.0 * w * centre;
                }
            }
            if j > 0 {
                let w = wy[j * nx + i];
                let nbr = idx - nx;
                if liquid[nbr] {
                    value += w * (centre - packed[index_of[nbr] as usize]);
                } else {
                    value += 2.0 * w * centre;
                }
            }
            if j + 1 < ny {
                let w = wy[(j + 1) * nx + i];
                let nbr = idx + nx;
                if liquid[nbr] {
                    value += w * (centre - packed[index_of[nbr] as usize]);
                } else {
                    value += 2.0 * w * centre;
                }
            }
            out[p] = value;
        }
    }
}

/// Solve a symmetric positive (semi-)definite weighted pressure
/// system `A p = rhs` by conjugate gradients with the operator
/// supplied as a closure (no matrix assembly). When
/// `subtract_mean` is set (the singular pure-Neumann case) the
/// mean of `rhs` is subtracted and iterates are kept in the
/// zero-mean gauge, exactly as in [`solve_pressure_cg`]; with a
/// Dirichlet face it is not set, so `rhs` is used as given.
/// Tolerance and iteration cap match the unweighted solvers.
fn solve_weighted_cg(
    rhs: &[f64],
    subtract_mean: bool,
    apply: impl Fn(&[f64], &mut [f64]),
) -> Vec<f64> {
    let n = rhs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut residual: Vec<f64> = if subtract_mean {
        let mean = rhs.iter().sum::<f64>() / n as f64;
        rhs.iter().map(|value| value - mean).collect()
    } else {
        rhs.to_vec()
    };
    let mut phi = vec![0.0; n];
    let initial_rs = dot(&residual, &residual);
    if !initial_rs.is_finite() || initial_rs == 0.0 {
        return phi;
    }
    let tolerance_rs = initial_rs * 1e-20;
    let mut direction = residual.clone();
    let mut rs = initial_rs;
    let mut operator_direction = vec![0.0; n];
    let max_iterations = 10 * n + 100;
    for _ in 0..max_iterations {
        apply(&direction, &mut operator_direction);
        let denom = dot(&direction, &operator_direction);
        if !denom.is_finite() || denom <= 0.0 {
            break;
        }
        let cg_alpha = rs / denom;
        if !cg_alpha.is_finite() {
            break;
        }
        for idx in 0..n {
            phi[idx] += cg_alpha * direction[idx];
            residual[idx] -= cg_alpha * operator_direction[idx];
        }
        if subtract_mean {
            let phi_mean = phi.iter().sum::<f64>() / n as f64;
            for value in &mut phi {
                *value -= phi_mean;
            }
        }
        let rs_new = dot(&residual, &residual);
        if !rs_new.is_finite() || rs_new <= tolerance_rs {
            break;
        }
        let beta = rs_new / rs;
        if !beta.is_finite() {
            break;
        }
        for idx in 0..n {
            direction[idx] = residual[idx] + beta * direction[idx];
        }
        rs = rs_new;
    }
    phi
}

impl PicFlip2d {
    /// Create a solver state.
    ///
    /// The grid velocities start as the particle-to-grid scatter of the
    /// initial particle velocities (faces receiving no particle weight
    /// start at `0`), so the grid and the particles are consistent for
    /// a first FLIP step; use [`PicFlip2d::set_uniform_grid_velocity`]
    /// or [`PicFlip2d::scatter_particles_to_grid`] to re-initialise the
    /// grid afterwards. `gravity` starts at `[0, 0]`, `viscosity` at
    /// `0`, `free_surface` at `false`, `vorticity_epsilon` at `0`,
    /// `multiphase` at `false`, `surface_tension` at `0`, every
    /// particle phase at [`Phase::A`], phase densities at `1`/`1`, and
    /// `projection_enabled` at `true` (see
    /// [`PicFlip2d::with_projection`] for constructing with projection
    /// off); set the public fields before stepping.
    ///
    /// # Errors
    ///
    /// Returns [`PicFlipError::InvalidInput`] if `nx` or `ny` is zero
    /// (or the face counts overflow), if `dx` is not finite and
    /// positive, if `flip_alpha` is not finite or outside `[0, 1]`, if
    /// any particle position/velocity is non-finite, or if any particle
    /// position lies outside the closed domain
    /// `[0, nx*dx] x [0, ny*dx]`. An empty particle list is allowed.
    pub fn new(
        nx: usize,
        ny: usize,
        dx: f64,
        particles: Vec<Particle>,
        flip_alpha: f64,
    ) -> Result<Self, PicFlipError> {
        let invalid = |message: String| Err(PicFlipError::InvalidInput(message));
        if nx == 0 || ny == 0 {
            return invalid(format!("nx and ny must be positive, got nx={nx}, ny={ny}"));
        }
        if !dx.is_finite() || dx <= 0.0 {
            return invalid(format!("dx must be finite and positive, got {dx}"));
        }
        if !flip_alpha.is_finite() || !(0.0..=1.0).contains(&flip_alpha) {
            return invalid(format!(
                "flip_alpha must be finite and in [0, 1], got {flip_alpha}"
            ));
        }
        let Some(nu_faces) = nx.checked_add(1).and_then(|w| w.checked_mul(ny)) else {
            return invalid("u face count (nx+1)*ny overflows usize".to_string());
        };
        let Some(nv_faces) = ny.checked_add(1).and_then(|h| nx.checked_mul(h)) else {
            return invalid("v face count nx*(ny+1) overflows usize".to_string());
        };
        let Some(n_cells) = nx.checked_mul(ny) else {
            return invalid("cell count nx*ny overflows usize".to_string());
        };
        let width = nx as f64 * dx;
        let height = ny as f64 * dx;
        if !width.is_finite() || !height.is_finite() {
            return invalid(format!(
                "domain extent must be finite, got width={width}, height={height}"
            ));
        }
        for (k, particle) in particles.iter().enumerate() {
            if !particle.position.iter().all(|c| c.is_finite())
                || !particle.velocity.iter().all(|c| c.is_finite())
            {
                return invalid(format!(
                    "particle {k} has a non-finite position or velocity"
                ));
            }
            let [x, y] = particle.position;
            if !(0.0..=width).contains(&x) || !(0.0..=height).contains(&y) {
                return invalid(format!(
                    "particle {k} position ({x}, {y}) is outside the domain [0, {width}] x [0, {height}]"
                ));
            }
        }
        let n_particles = particles.len();
        let mut sim = Self {
            nx,
            ny,
            dx,
            particles,
            u: vec![0.0; nu_faces],
            v: vec![0.0; nv_faces],
            flip_alpha,
            gravity: [0.0, 0.0],
            viscosity: 0.0,
            projection_enabled: true,
            free_surface: false,
            vorticity_epsilon: 0.0,
            multiphase: false,
            surface_tension: 0.0,
            phases: vec![Phase::A; n_particles],
            rho_a: 1.0,
            rho_b: 1.0,
            last_pressure: vec![0.0; n_cells],
            projection_dt: 1.0,
        };
        sim.scatter_particles_to_grid();
        Ok(sim)
    }

    /// Create a solver state like [`PicFlip2d::new`], but with pressure
    /// projection explicitly enabled or disabled in [`PicFlip2d::step`].
    /// Passing `project = true` is identical to `new` (projection on by
    /// default); passing `false` reproduces the unprojected pipeline.
    ///
    /// # Errors
    ///
    /// Returns the same [`PicFlipError::InvalidInput`] as
    /// [`PicFlip2d::new`] for the same invalid grid, spacing, blend
    /// factor, or particle state.
    pub fn with_projection(
        nx: usize,
        ny: usize,
        dx: f64,
        particles: Vec<Particle>,
        flip_alpha: f64,
        project: bool,
    ) -> Result<Self, PicFlipError> {
        let mut sim = Self::new(nx, ny, dx, particles, flip_alpha)?;
        sim.projection_enabled = project;
        Ok(sim)
    }

    /// Enable or disable the divergence-free pressure projection in
    /// [`PicFlip2d::step`] (see the module documentation). With
    /// projection disabled the grid velocity after the grid forces is
    /// used unchanged.
    pub fn set_projection_enabled(&mut self, enabled: bool) {
        self.projection_enabled = enabled;
    }

    /// Create a solver state like [`PicFlip2d::new`], but with the
    /// free-surface pressure treatment explicitly enabled or disabled
    /// (see the module documentation). Passing `free_surface = true`
    /// restricts the pressure solve to liquid cells with a
    /// homogeneous Dirichlet condition on liquid-air faces; passing
    /// `false` is identical to `new` (all-cell Neumann projection).
    /// `PicFlip2d::new` defaults to `free_surface = false` so existing
    /// behaviour and results are preserved exactly.
    ///
    /// # Errors
    ///
    /// Returns the same [`PicFlipError::InvalidInput`] as
    /// [`PicFlip2d::new`] for the same invalid grid, spacing, blend
    /// factor, or particle state.
    pub fn with_free_surface(
        nx: usize,
        ny: usize,
        dx: f64,
        particles: Vec<Particle>,
        flip_alpha: f64,
        free_surface: bool,
    ) -> Result<Self, PicFlipError> {
        let mut sim = Self::new(nx, ny, dx, particles, flip_alpha)?;
        sim.free_surface = free_surface;
        Ok(sim)
    }

    /// Enable or disable the free-surface pressure treatment in
    /// [`PicFlip2d::step`] / [`PicFlip2d::project_incompressible`]
    /// (see the module documentation and
    /// [`free_surface`](PicFlip2d::free_surface)). It has no effect
    /// while projection is disabled.
    pub fn set_free_surface(&mut self, enabled: bool) {
        self.free_surface = enabled;
    }

    /// Set the vorticity-confinement strength `epsilon` (see
    /// [`vorticity_epsilon`](PicFlip2d::vorticity_epsilon) and the
    /// module documentation). A non-finite `epsilon` is stored as
    /// `0` (confinement off); a finite negative value is stored as
    /// given but disables confinement in [`PicFlip2d::step`], which
    /// only applies positive finite strengths.
    pub fn set_vorticity_confinement(&mut self, epsilon: f64) {
        self.vorticity_epsilon = if epsilon.is_finite() { epsilon } else { 0.0 };
    }

    /// Phase of particle `idx`; missing entries (a `phases` vector
    /// shorter than `particles`, possible only by mutating the
    /// public `particles` field directly) read as [`Phase::A`].
    fn phase_of(&self, idx: usize) -> Phase {
        self.phases.get(idx).copied().unwrap_or(Phase::A)
    }

    /// Sanitized density of a phase: the stored value when finite
    /// and positive, else `1`.
    fn density_of_phase(&self, phase: Phase) -> f64 {
        let rho = match phase {
            Phase::A => self.rho_a,
            Phase::B => self.rho_b,
        };
        if rho.is_finite() && rho > 0.0 {
            rho
        } else {
            1.0
        }
    }

    /// Per-cell particle counts as `(n_a, n_b)` pairs,
    /// length `nx * ny` row-major (empty for an invalid grid).
    fn cell_phase_counts(&self) -> Vec<(usize, usize)> {
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return Vec::new();
        }
        let mut counts = vec![(0_usize, 0_usize); self.nx * self.ny];
        for (idx, particle) in self.particles.iter().enumerate() {
            let fx = clamp_finite(particle.position[0] / self.dx, 0.0, (self.nx - 1) as f64);
            let fy = clamp_finite(particle.position[1] / self.dx, 0.0, (self.ny - 1) as f64);
            let cell = fy.floor() as usize * self.nx + fx.floor() as usize;
            match self.phase_of(idx) {
                Phase::A => counts[cell].0 += 1,
                Phase::B => counts[cell].1 += 1,
            }
        }
        counts
    }

    /// Per-cell mixture density `(n_a*rho_a + n_b*rho_b)/(n_a+n_b)`;
    /// empty cells take the phase-A density as reference (see the
    /// module documentation). Length `nx * ny` (empty if invalid).
    fn cell_phase_densities(&self) -> Vec<f64> {
        let rho_a = self.density_of_phase(Phase::A);
        let rho_b = self.density_of_phase(Phase::B);
        self.cell_phase_counts()
            .iter()
            .map(|&(na, nb)| {
                let total = na + nb;
                if total > 0 {
                    (na as f64 * rho_a + nb as f64 * rho_b) / total as f64
                } else {
                    rho_a
                }
            })
            .collect()
    }

    /// Harmonic face inverse densities from cell densities:
    /// `1/rho_face = (1/rho_L + 1/rho_R)/2` on interior faces and
    /// the single adjacent inverse at wall faces. Returns
    /// `(wx, wy)` in MAC face layout.
    fn face_inverse_densities(&self, rho_cell: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let rho_a = self.density_of_phase(Phase::A);
        let inv = |idx: usize| -> f64 {
            let rho = rho_cell.get(idx).copied().unwrap_or(rho_a);
            1.0 / if rho.is_finite() && rho > 0.0 {
                rho
            } else {
                rho_a
            }
        };
        let mut wx = vec![0.0; (self.nx + 1) * self.ny];
        for j in 0..self.ny {
            for i in 0..=self.nx {
                let w = if i > 0 && i < self.nx {
                    0.5 * (inv(j * self.nx + i - 1) + inv(j * self.nx + i))
                } else if i > 0 {
                    inv(j * self.nx + i - 1)
                } else {
                    inv(j * self.nx + i)
                };
                wx[j * (self.nx + 1) + i] = w;
            }
        }
        let mut wy = vec![0.0; self.nx * (self.ny + 1)];
        for j in 0..=self.ny {
            for i in 0..self.nx {
                let w = if j > 0 && j < self.ny {
                    0.5 * (inv((j - 1) * self.nx + i) + inv(j * self.nx + i))
                } else if j > 0 {
                    inv((j - 1) * self.nx + i)
                } else {
                    inv(j * self.nx + i)
                };
                wy[j * self.nx + i] = w;
            }
        }
        (wx, wy)
    }

    /// Set the phase of every particle, in particle order (see the
    /// module documentation). On error the current phases are left
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`PicFlipError::InvalidInput`] if `phases` does not
    /// have exactly one entry per particle.
    pub fn set_particle_phases(&mut self, phases: &[Phase]) -> Result<(), PicFlipError> {
        if phases.len() != self.particles.len() {
            return Err(PicFlipError::InvalidInput(format!(
                "phase count must match particle count {}, got {}",
                self.particles.len(),
                phases.len()
            )));
        }
        self.phases = phases.to_vec();
        Ok(())
    }

    /// Per-particle phases, in particle order (all [`Phase::A`]
    /// until [`PicFlip2d::set_particle_phases`] is called).
    pub fn particle_phases(&self) -> &[Phase] {
        &self.phases
    }

    /// Set the phase densities `rho_a` and `rho_b` used by
    /// [`PicFlip2d::density_field`] and the variable-density
    /// projection (defaults `1`/`1`). On error the current
    /// densities are left unchanged. Enabling multiphase is not
    /// done here; see [`PicFlip2d::set_multiphase`].
    ///
    /// # Errors
    ///
    /// Returns [`PicFlipError::InvalidInput`] if either density is
    /// non-finite or not positive.
    pub fn set_phase_densities(&mut self, a: f64, b: f64) -> Result<(), PicFlipError> {
        if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
            return Err(PicFlipError::InvalidInput(format!(
                "phase densities must be finite and positive, got rho_a={a}, rho_b={b}"
            )));
        }
        self.rho_a = a;
        self.rho_b = b;
        Ok(())
    }

    /// Current phase densities `(rho_a, rho_b)`.
    pub fn phase_densities(&self) -> (f64, f64) {
        (self.rho_a, self.rho_b)
    }

    /// Enable or disable the variable-density two-phase projection
    /// (see the module documentation and
    /// [`multiphase`](PicFlip2d::multiphase)). With `true` the
    /// projection uses harmonic face densities from the configured
    /// phase densities (which default to `1`/`1` if
    /// [`PicFlip2d::set_phase_densities`] was never called); with
    /// `false` the original unit-density path is used unchanged.
    pub fn set_multiphase(&mut self, enabled: bool) {
        self.multiphase = enabled;
    }

    /// Set the CSF surface-tension coefficient `sigma` (see the
    /// module documentation): `0` disables surface tension. A
    /// finite positive `sigma` also auto-enables multiphase (via
    /// [`PicFlip2d::set_multiphase`]), since the CSF force is only
    /// defined between the two phases; setting `sigma = 0` does
    /// not disable multiphase. A non-finite `sigma` is stored as
    /// `0`; a finite negative value is stored as given but
    /// disables the force in [`PicFlip2d::step`].
    pub fn set_surface_tension(&mut self, sigma: f64) {
        self.surface_tension = if sigma.is_finite() { sigma } else { 0.0 };
        if sigma.is_finite() && sigma > 0.0 {
            self.multiphase = true;
        }
    }

    /// Diagnostic cell density field: length `nx * ny`, row-major,
    /// with `(n_a*rho_a + n_b*rho_b)/dx^2` per cell (phase density
    /// times unit particle mass, per cell volume `dx^2`; see the
    /// module documentation for how this differs from the mixture
    /// density used by the projection). An invalid grid (zero
    /// dimension or non-positive spacing, possible only by mutating
    /// the public fields) yields an empty field.
    pub fn density_field(&self) -> Vec<f64> {
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return Vec::new();
        }
        let rho_a = self.density_of_phase(Phase::A);
        let rho_b = self.density_of_phase(Phase::B);
        let cell_volume = self.dx * self.dx;
        self.cell_phase_counts()
            .iter()
            .map(|&(na, nb)| (na as f64 * rho_a + nb as f64 * rho_b) / cell_volume)
            .collect()
    }

    /// Liquid-cell mask recomputed from the current particle
    /// positions: length `nx * ny`, row-major as `liquid[j * nx + i]`,
    /// `true` for every cell containing at least one particle (cell
    /// `(i, j)` covers `[i*dx, (i+1)*dx) x [j*dx, (j+1)*dx)`, with
    /// positions on the far domain edge clamped into the last cell).
    /// Cells without particles are air. A grid with zero dimension
    /// (possible only by mutating the public fields) yields an empty
    /// mask.
    pub fn liquid_cells(&self) -> Vec<bool> {
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return Vec::new();
        }
        let mut liquid = vec![false; self.nx * self.ny];
        for particle in &self.particles {
            let fx = clamp_finite(particle.position[0] / self.dx, 0.0, (self.nx - 1) as f64);
            let fy = clamp_finite(particle.position[1] / self.dx, 0.0, (self.ny - 1) as f64);
            let i = fx.floor() as usize;
            let j = fy.floor() as usize;
            liquid[j * self.nx + i] = true;
        }
        liquid
    }

    /// Whether row-major cell `cell` (`j * nx + i`, see
    /// [`liquid_cells`](PicFlip2d::liquid_cells)) is a free-surface
    /// cell: liquid, with at least one in-domain air neighbour.
    /// Out-of-range indices and air cells return `false`. Domain-wall
    /// neighbours do not count (they are Neumann walls, not air).
    pub fn is_free_surface_cell(&self, cell: usize) -> bool {
        if self.nx == 0 || self.ny == 0 {
            return false;
        }
        let liquid = self.liquid_cells();
        is_free_surface_cell_in(&liquid, self.nx, self.ny, cell)
    }

    /// Apply the Fedkiw vorticity-confinement force to the face
    /// velocities for one step of length `dt` (see the module
    /// documentation for the formula and sign convention):
    /// cell-centred velocities are the face averages
    /// `uc = (u_L + u_R)/2`, `vc = (v_B + v_T)/2`;
    /// `omega = d(vc)/dx - d(uc)/dy` by central differences (edge
    /// cells replicate the boundary value); `N = grad|omega|/|grad|omega||`
    /// by central differences (`N = 0` where the gradient vanishes);
    /// the cell force is `f = epsilon * dx * omega * (N_y, -N_x)`;
    /// and each face receives the average of the adjacent cell
    /// forces (the single adjacent cell at a wall), i.e.
    /// `u += dt * f_x_face`, `v += dt * f_y_face`.
    /// A non-positive, non-finite, or zero `epsilon`, an invalid
    /// `dt`, or a grid whose face lengths do not match the MAC
    /// layout makes the call a no-op.
    pub fn apply_vorticity_confinement(&mut self, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let epsilon = self.vorticity_epsilon;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return;
        }
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return;
        }
        if self.u.len() != (self.nx + 1) * self.ny || self.v.len() != self.nx * (self.ny + 1) {
            return;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let mut uc = vec![0.0; nx * ny];
        let mut vc = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                uc[idx] = 0.5 * (self.u[j * (nx + 1) + i] + self.u[j * (nx + 1) + i + 1]);
                vc[idx] = 0.5 * (self.v[j * nx + i] + self.v[(j + 1) * nx + i]);
            }
        }
        let at = |field: &[f64], i: i64, j: i64| -> f64 {
            let ii = i.clamp(0, nx as i64 - 1) as usize;
            let jj = j.clamp(0, ny as i64 - 1) as usize;
            field[jj * nx + ii]
        };
        let mut omega = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let dv_dx = (at(&vc, i as i64 + 1, j as i64) - at(&vc, i as i64 - 1, j as i64))
                    / (2.0 * dx);
                let du_dy = (at(&uc, i as i64, j as i64 + 1) - at(&uc, i as i64, j as i64 - 1))
                    / (2.0 * dx);
                omega[idx] = dv_dx - du_dy;
            }
        }
        let mut force_x = vec![0.0; nx * ny];
        let mut force_y = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let gx = (at(&omega, i as i64 + 1, j as i64).abs()
                    - at(&omega, i as i64 - 1, j as i64).abs())
                    / (2.0 * dx);
                let gy = (at(&omega, i as i64, j as i64 + 1).abs()
                    - at(&omega, i as i64, j as i64 - 1).abs())
                    / (2.0 * dx);
                let grad_norm = (gx * gx + gy * gy).sqrt();
                if grad_norm.is_finite() && grad_norm > 0.0 {
                    let scale = epsilon * dx * omega[idx] / grad_norm;
                    force_x[idx] = scale * gy;
                    force_y[idx] = -scale * gx;
                }
            }
        }
        for j in 0..ny {
            for i in 0..=nx {
                let left = if i > 0 {
                    force_x[j * nx + i - 1]
                } else {
                    force_x[j * nx]
                };
                let right = if i < nx {
                    force_x[j * nx + i]
                } else {
                    force_x[j * nx + nx - 1]
                };
                self.u[j * (nx + 1) + i] += dt * 0.5 * (left + right);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let below = if j > 0 {
                    force_y[(j - 1) * nx + i]
                } else {
                    force_y[i]
                };
                let above = if j < ny {
                    force_y[j * nx + i]
                } else {
                    force_y[(ny - 1) * nx + i]
                };
                self.v[j * nx + i] += dt * 0.5 * (below + above);
            }
        }
    }

    /// Apply the CSF surface-tension force to the face velocities
    /// for one step of length `dt` (see the module documentation
    /// for the full formulation): the indicator is the phase-A
    /// fraction per cell, 3x3 box-blurred with edge replication;
    /// its central-difference gradient gives `n_hat` where the
    /// gradient magnitude exceeds `1e-6` (and `0` elsewhere);
    /// `kappa = -div(n_hat)`; cell force density
    /// `f = sigma*kappa*grad(phi_A)`; each face receives the
    /// average of the adjacent cell forces (the single adjacent
    /// cell at a wall), i.e. `dt * f_face / rho_face` with the
    /// harmonic face density. A no-op unless multiphase is enabled,
    /// `sigma` is finite and positive, `dt` is finite and
    /// positive, and the face lengths match the MAC layout.
    pub fn apply_surface_tension(&mut self, dt: f64) {
        if !self.multiphase {
            return;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let sigma = self.surface_tension;
        if !sigma.is_finite() || sigma <= 0.0 {
            return;
        }
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return;
        }
        if self.u.len() != (self.nx + 1) * self.ny || self.v.len() != self.nx * (self.ny + 1) {
            return;
        }
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let counts = self.cell_phase_counts();
        if counts.len() != nx * ny {
            return;
        }
        let mut fraction_a = vec![0.0; nx * ny];
        for (idx, &(na, nb)) in counts.iter().enumerate() {
            let total = na + nb;
            fraction_a[idx] = if total > 0 {
                na as f64 / total as f64
            } else {
                0.0
            };
        }
        let at = |field: &[f64], i: i64, j: i64| -> f64 {
            let ii = i.clamp(0, nx as i64 - 1) as usize;
            let jj = j.clamp(0, ny as i64 - 1) as usize;
            field[jj * nx + ii]
        };
        let mut smoothed = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let mut sum = 0.0;
                for dj in -1_i64..=1 {
                    for di in -1_i64..=1 {
                        sum += at(&fraction_a, i as i64 + di, j as i64 + dj);
                    }
                }
                smoothed[j * nx + i] = sum / 9.0;
            }
        }
        let mut grad_x = vec![0.0; nx * ny];
        let mut grad_y = vec![0.0; nx * ny];
        let mut normal_x = vec![0.0; nx * ny];
        let mut normal_y = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let gx = (at(&smoothed, i as i64 + 1, j as i64)
                    - at(&smoothed, i as i64 - 1, j as i64))
                    / (2.0 * dx);
                let gy = (at(&smoothed, i as i64, j as i64 + 1)
                    - at(&smoothed, i as i64, j as i64 - 1))
                    / (2.0 * dx);
                grad_x[idx] = gx;
                grad_y[idx] = gy;
                let grad_norm = (gx * gx + gy * gy).sqrt();
                if grad_norm.is_finite() && grad_norm > 1e-6 {
                    normal_x[idx] = gx / grad_norm;
                    normal_y[idx] = gy / grad_norm;
                }
            }
        }
        let rho_cell = self.cell_phase_densities();
        let (wx, wy) = self.face_inverse_densities(&rho_cell);
        let mut force_x = vec![0.0; nx * ny];
        let mut force_y = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let dnx_dx = (at(&normal_x, i as i64 + 1, j as i64)
                    - at(&normal_x, i as i64 - 1, j as i64))
                    / (2.0 * dx);
                let dny_dy = (at(&normal_y, i as i64, j as i64 + 1)
                    - at(&normal_y, i as i64, j as i64 - 1))
                    / (2.0 * dx);
                let kappa = -(dnx_dx + dny_dy);
                force_x[idx] = sigma * kappa * grad_x[idx];
                force_y[idx] = sigma * kappa * grad_y[idx];
            }
        }
        for j in 0..ny {
            for i in 0..=nx {
                let left = if i > 0 {
                    force_x[j * nx + i - 1]
                } else {
                    force_x[j * nx]
                };
                let right = if i < nx {
                    force_x[j * nx + i]
                } else {
                    force_x[j * nx + nx - 1]
                };
                let face = j * (nx + 1) + i;
                self.u[face] += dt * 0.5 * (left + right) * wx[face];
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let below = if j > 0 {
                    force_y[(j - 1) * nx + i]
                } else {
                    force_y[i]
                };
                let above = if j < ny {
                    force_y[j * nx + i]
                } else {
                    force_y[(ny - 1) * nx + i]
                };
                let face = j * nx + i;
                self.v[face] += dt * 0.5 * (below + above) * wy[face];
            }
        }
    }

    /// Set every `u` face to `u` and every `v` face to `v` (for example
    /// to initialise a uniform translation exactly, overriding the
    /// construction scatter). Non-finite inputs are stored as `0` so
    /// the grid state stays finite.
    pub fn set_uniform_grid_velocity(&mut self, u: f64, v: f64) {
        let u = if u.is_finite() { u } else { 0.0 };
        let v = if v.is_finite() { v } else { 0.0 };
        self.u.fill(u);
        self.v.fill(v);
    }

    /// Replace the face velocities with the given arrays: `u` must have
    /// length `(nx + 1) * ny` and `v` length `nx * (ny + 1)`, both
    /// finite. This is a test/setup helper for prescribing a grid field
    /// directly (for example a divergent sinusoidal field for a
    /// projection test) without going through the particle scatter.
    /// On error the current grid velocity is left unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`PicFlipError::InvalidInput`] if either length
    /// mismatches the MAC layout or any value is non-finite.
    pub fn set_face_velocities(&mut self, u: &[f64], v: &[f64]) -> Result<(), PicFlipError> {
        if u.len() != self.u.len() || v.len() != self.v.len() {
            return Err(PicFlipError::InvalidInput(format!(
                "face velocity lengths must be u={} and v={}, got u={} and v={}",
                self.u.len(),
                self.v.len(),
                u.len(),
                v.len()
            )));
        }
        if !u.iter().chain(v).all(|value| value.is_finite()) {
            return Err(PicFlipError::InvalidInput(
                "face velocities must be finite".to_string(),
            ));
        }
        self.u.copy_from_slice(u);
        self.v.copy_from_slice(v);
        Ok(())
    }

    /// Recompute the grid velocities from the particle velocities by
    /// bilinear (PIC) scatter: each face value becomes
    /// `sum(w_p * v_p) / sum(w_p)` over the particles whose stencil
    /// reaches it. Faces with zero total weight keep their current
    /// velocity. [`PicFlip2d::new`] calls this once; call it again
    /// after editing particle velocities by hand if the grid should
    /// be made consistent with them before a FLIP step.
    pub fn scatter_particles_to_grid(&mut self) {
        let (nu_fw, nu_fh) = (self.nx + 1, self.ny);
        let (nv_fw, nv_fh) = (self.nx, self.ny + 1);
        let mut u_num = vec![0.0; self.u.len()];
        let mut u_den = vec![0.0; self.u.len()];
        let mut v_num = vec![0.0; self.v.len()];
        let mut v_den = vec![0.0; self.v.len()];
        for particle in &self.particles {
            let fx = particle.position[0] / self.dx;
            let fy = particle.position[1] / self.dx;
            scatter_add(
                &mut u_num,
                &mut u_den,
                nu_fw,
                nu_fh,
                fx,
                fy - 0.5,
                particle.velocity[0],
            );
            scatter_add(
                &mut v_num,
                &mut v_den,
                nv_fw,
                nv_fh,
                fx - 0.5,
                fy,
                particle.velocity[1],
            );
        }
        for (idx, grid) in self.u.iter_mut().enumerate() {
            if u_den[idx] > 0.0 {
                *grid = u_num[idx] / u_den[idx];
            }
        }
        for (idx, grid) in self.v.iter_mut().enumerate() {
            if v_den[idx] > 0.0 {
                *grid = v_num[idx] / v_den[idx];
            }
        }
    }

    /// Bilinearly sample the grid velocity at `p = [x, y]`.
    ///
    /// The `u` component interpolates the x-faces located at
    /// `(i*dx, (j+0.5)*dx)` and the `v` component the y-faces at
    /// `((i+0.5)*dx, j*dx)`. The point is clamped to the domain
    /// `[0, nx*dx] x [0, ny*dx]` and each face-index coordinate is
    /// clamped to the available faces, so the sample never
    /// extrapolates (a non-finite coordinate samples from the
    /// corresponding domain edge).
    pub fn sample_velocity(&self, p: [f64; 2]) -> [f64; 2] {
        sample_faces(&self.u, &self.v, self.nx, self.ny, self.dx, p)
    }

    /// Project the face velocities to discrete divergence-free form
    /// (Helmholtz projection) with a cell-centred pressure Poisson
    /// solve: conjugate gradients on the cell pressures for the
    /// 5-point Neumann Laplacian (see the module documentation),
    /// then subtract the pressure gradient from the interior faces.
    /// Density is taken as `1` and the factor `dt / rho` is absorbed
    /// into the scaled potential `phi`, so the correction is
    /// `u -= grad(phi)` component-wise on the staggered faces and is
    /// independent of any time step. Boundary faces are unchanged
    /// (homogeneous Neumann pressure condition), so the cell
    /// divergence is driven to its spatial mean (zero for
    /// zero-net-boundary-flux fields). [`PicFlip2d::step`] calls this
    /// after the grid forces when projection is enabled. A grid whose
    /// face lengths do not match the MAC layout is left unchanged.
    /// With multiphase enabled the variable-density form of the
    /// module documentation is used instead: harmonic face
    /// densities in the operator, right-hand side `-div*dx^2/dt`
    /// with `dt` the most recent [`PicFlip2d::step`] length
    /// (`1` before the first step, for direct calls), correction
    /// `u -= (dt/rho_face) grad(p)`, and the physical pressure
    /// stored for [`PicFlip2d::last_pressure`]. In the legacy path
    /// `last_pressure` stores `phi/dt` at the same `dt`.
    pub fn project_incompressible(&mut self) {
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return;
        }
        if self.u.len() != (self.nx + 1) * self.ny || self.v.len() != self.nx * (self.ny + 1) {
            return;
        }
        let divergences = cell_divergences(&self.u, &self.v, self.nx, self.ny, self.dx);
        let dt = if self.projection_dt.is_finite() && self.projection_dt > 0.0 {
            self.projection_dt
        } else {
            1.0
        };
        if self.multiphase {
            self.project_variable_density(&divergences, dt);
            return;
        }
        if self.free_surface {
            let phi = self.project_free_surface(&divergences);
            self.last_pressure = phi.iter().map(|value| value / dt).collect();
            return;
        }
        let rhs: Vec<f64> = divergences
            .iter()
            .map(|div| -div * self.dx * self.dx)
            .collect();
        let phi = solve_pressure_cg(&rhs, self.nx, self.ny);
        self.last_pressure = phi.iter().map(|value| value / dt).collect();
        // Interior faces only: wall faces keep their velocity under
        // the homogeneous Neumann condition (ghost pressure equal to
        // the boundary-cell pressure gives a zero normal gradient).
        for j in 0..self.ny {
            for i in 1..self.nx {
                let idx = j * (self.nx + 1) + i;
                self.u[idx] -= (phi[j * self.nx + i] - phi[j * self.nx + i - 1]) / self.dx;
            }
        }
        for j in 1..self.ny {
            for i in 0..self.nx {
                let idx = j * self.nx + i;
                self.v[idx] -= (phi[j * self.nx + i] - phi[(j - 1) * self.nx + i]) / self.dx;
            }
        }
    }

    /// Free-surface pressure projection used by
    /// [`project_incompressible`](PicFlip2d::project_incompressible)
    /// when [`free_surface`](PicFlip2d::free_surface) is enabled:
    /// pack the liquid cells (see
    /// [`liquid_cells`](PicFlip2d::liquid_cells); with no liquid cells
    /// there is nothing to correct), solve the packed system of
    /// [`solve_free_surface_cg`] for `phi` with right-hand side
    /// `-div * dx^2` on liquid cells, then subtract the face gradient:
    /// liquid-liquid faces use the centre-to-centre difference,
    /// liquid-air faces use the half-cell Dirichlet gradient
    /// (`-2*phi_liquid/dx` or `+2*phi_liquid/dx` by orientation, the
    /// ghost centre value being `-phi_liquid`), air-air faces and
    /// wall faces are unchanged. This gradient is exactly the one
    /// the packed operator discretises, so the liquid-cell
    /// divergences are driven to zero (air-cell divergences are not
    /// constrained).
    fn project_free_surface(&mut self, divergences: &[f64]) -> Vec<f64> {
        let liquid = self.liquid_cells();
        if liquid.len() != self.nx * self.ny {
            return vec![0.0; self.nx * self.ny];
        }
        let mut index_of = vec![-1_i64; self.nx * self.ny];
        let mut packed_rhs: Vec<f64> = Vec::new();
        for (idx, &is_liquid) in liquid.iter().enumerate() {
            if is_liquid {
                index_of[idx] = packed_rhs.len() as i64;
                packed_rhs.push(-divergences[idx] * self.dx * self.dx);
            }
        }
        if packed_rhs.is_empty() {
            return vec![0.0; self.nx * self.ny];
        }
        let has_dirichlet =
            (0..liquid.len()).any(|idx| is_free_surface_cell_in(&liquid, self.nx, self.ny, idx));
        let packed_phi = solve_free_surface_cg(
            &packed_rhs,
            &liquid,
            &index_of,
            self.nx,
            self.ny,
            has_dirichlet,
        );
        // Full-grid phi (air cells unused; liquid-air faces use the
        // ghost value -phi_liquid explicitly below).
        let mut phi = vec![0.0; self.nx * self.ny];
        for (idx, &is_liquid) in liquid.iter().enumerate() {
            if is_liquid {
                phi[idx] = packed_phi[index_of[idx] as usize];
            }
        }
        for j in 0..self.ny {
            for i in 1..self.nx {
                let left = j * self.nx + i - 1;
                let right = j * self.nx + i;
                let grad = match (liquid[left], liquid[right]) {
                    (true, true) => (phi[right] - phi[left]) / self.dx,
                    (true, false) => -2.0 * phi[left] / self.dx,
                    (false, true) => 2.0 * phi[right] / self.dx,
                    (false, false) => 0.0,
                };
                self.u[j * (self.nx + 1) + i] -= grad;
            }
        }
        for j in 1..self.ny {
            for i in 0..self.nx {
                let below = (j - 1) * self.nx + i;
                let above = j * self.nx + i;
                let grad = match (liquid[below], liquid[above]) {
                    (true, true) => (phi[above] - phi[below]) / self.dx,
                    (true, false) => -2.0 * phi[below] / self.dx,
                    (false, true) => 2.0 * phi[above] / self.dx,
                    (false, false) => 0.0,
                };
                self.v[j * self.nx + i] -= grad;
            }
        }
        phi
    }

    /// Variable-density (multiphase) pressure projection dispatched
    /// from [`project_incompressible`](PicFlip2d::project_incompressible):
    /// harmonic face densities in the CG operator
    /// (`apply_pressure_operator_weighted` /
    /// `apply_free_surface_operator_weighted`), right-hand side
    /// `-div*dx^2/dt`, physical pressure `p` stored in
    /// `last_pressure`, and correction `u -= (dt/rho_face) grad(p)`
    /// per face. Wall faces keep their velocity (Neumann) in the
    /// all-cell path; the free-surface path keeps its Dirichlet
    /// liquid-air faces (see the module documentation).
    fn project_variable_density(&mut self, divergences: &[f64], dt: f64) {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let rho_cell = self.cell_phase_densities();
        let (wx, wy) = self.face_inverse_densities(&rho_cell);
        if self.free_surface {
            self.project_free_surface_variable_density(divergences, dt, &wx, &wy);
            return;
        }
        let rhs: Vec<f64> = divergences.iter().map(|div| -div * dx * dx / dt).collect();
        let pressure = {
            let apply = |phi: &[f64], out: &mut [f64]| {
                apply_pressure_operator_weighted(phi, nx, ny, &wx, &wy, out);
            };
            solve_weighted_cg(&rhs, true, apply)
        };
        self.last_pressure = pressure.clone();
        for j in 0..ny {
            for i in 1..nx {
                let idx = j * (nx + 1) + i;
                self.u[idx] -=
                    dt * wx[idx] * (pressure[j * nx + i] - pressure[j * nx + i - 1]) / dx;
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                self.v[idx] -=
                    dt * wy[idx] * (pressure[j * nx + i] - pressure[(j - 1) * nx + i]) / dx;
            }
        }
    }

    /// Packed variable-density free-surface projection: liquid
    /// cells are those containing a particle of either phase, the
    /// weighted packed operator of
    /// `apply_free_surface_operator_weighted` is solved with
    /// right-hand side `-div*dx^2/dt`, and liquid-air faces use
    /// the half-cell Dirichlet gradient scaled by `dt/rho_face`
    /// with `rho_face` the adjacent liquid cell density.
    fn project_free_surface_variable_density(
        &mut self,
        divergences: &[f64],
        dt: f64,
        wx: &[f64],
        wy: &[f64],
    ) {
        let (nx, ny, dx) = (self.nx, self.ny, self.dx);
        let liquid = self.liquid_cells();
        if liquid.len() != nx * ny {
            self.last_pressure = vec![0.0; nx * ny];
            return;
        }
        let mut index_of = vec![-1_i64; nx * ny];
        let mut packed_rhs: Vec<f64> = Vec::new();
        for (idx, &is_liquid) in liquid.iter().enumerate() {
            if is_liquid {
                index_of[idx] = packed_rhs.len() as i64;
                packed_rhs.push(-divergences[idx] * dx * dx / dt);
            }
        }
        if packed_rhs.is_empty() {
            self.last_pressure = vec![0.0; nx * ny];
            return;
        }
        let has_dirichlet =
            (0..liquid.len()).any(|idx| is_free_surface_cell_in(&liquid, nx, ny, idx));
        let packed_pressure = {
            let apply = |packed: &[f64], out: &mut [f64]| {
                apply_free_surface_operator_weighted(
                    packed,
                    &liquid,
                    &index_of,
                    nx,
                    ny,
                    (wx, wy),
                    out,
                );
            };
            solve_weighted_cg(&packed_rhs, !has_dirichlet, apply)
        };
        let mut pressure = vec![0.0; nx * ny];
        for (idx, &is_liquid) in liquid.iter().enumerate() {
            if is_liquid {
                pressure[idx] = packed_pressure[index_of[idx] as usize];
            }
        }
        self.last_pressure = pressure.clone();
        for j in 0..ny {
            for i in 1..nx {
                let left = j * nx + i - 1;
                let right = j * nx + i;
                let grad = match (liquid[left], liquid[right]) {
                    (true, true) => (pressure[right] - pressure[left]) / dx,
                    (true, false) => -2.0 * pressure[left] / dx,
                    (false, true) => 2.0 * pressure[right] / dx,
                    (false, false) => 0.0,
                };
                let face = j * (nx + 1) + i;
                self.u[face] -= dt * wx[face] * grad;
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let below = (j - 1) * nx + i;
                let above = j * nx + i;
                let grad = match (liquid[below], liquid[above]) {
                    (true, true) => (pressure[above] - pressure[below]) / dx,
                    (true, false) => -2.0 * pressure[below] / dx,
                    (false, true) => 2.0 * pressure[above] / dx,
                    (false, false) => 0.0,
                };
                let face = j * nx + i;
                self.v[face] -= dt * wy[face] * grad;
            }
        }
    }

    /// Advance the state by `dt`.
    ///
    /// 1. **Particle-to-grid.** Particle velocities are scattered to the
    ///    faces (weighted average per face; faces with zero weight keep
    ///    their previous velocity) via
    ///    [`scatter_particles_to_grid`](PicFlip2d::scatter_particles_to_grid),
    ///    and the result is saved.
    /// 2. **Grid forces.** Gravity adds `dt * gravity` to the
    ///    respective faces (`u += dt*gx`, `v += dt*gy`; non-finite
    ///    gravity components act as `0`). Then explicit viscosity
    ///    diffusion applies
    ///    `new = old + r * (neighbour sum - 4*old)` per face array
    ///    with `r = clamp(viscosity * dt / dx^2, 0, 0.25)` (the 2D
    ///    explicit-diffusion stability limit; edge neighbours
    ///    replicate, i.e. a zero-flux boundary on each face array).
    ///    A non-positive `viscosity` disables diffusion. Finally the
    ///    optional vorticity confinement force (see
    ///    [`PicFlip2d::apply_vorticity_confinement`], strength
    ///    [`vorticity_epsilon`](PicFlip2d::vorticity_epsilon); skipped
    ///    unless it is finite and positive) is added to the faces.
    ///    The optional CSF surface-tension force (see
    ///    [`PicFlip2d::apply_surface_tension`], strength
    ///    [`surface_tension`](PicFlip2d::surface_tension); skipped
    ///    unless multiphase is enabled and it is finite and
    ///    positive) is then added to the faces. The full step order
    ///    is therefore: scatter, grid forces (gravity, viscosity),
    ///    vorticity confinement, surface tension, walls, pressure
    ///    projection, PIC/FLIP blend, advection. The walls set the
    ///    velocity through the faces on the domain boundary to zero.
    /// 3. **Pressure projection.** When projection is enabled, the
    ///    face velocities are projected to divergence-free form via
    ///    [`project_incompressible`](PicFlip2d::project_incompressible)
    ///    (see the module documentation), so the grid velocity used
    ///    for the blend and advection below — and hence the FLIP
    ///    delta, which is measured against the scattered particle
    ///    velocity — is the projected one.
    /// 4. **PIC/FLIP blend.** With `delta = new_grid - scattered_grid`,
    ///    each particle velocity becomes
    ///    `(1 - alpha) * sample(new_grid) + alpha * (v_p + sample(delta))`,
    ///    both samples bilinear at the particle position.
    /// 5. **Advection.** Particles move by RK2 midpoint through the
    ///    new grid velocity: `v1 = sample(p)`,
    ///    `p_mid = p + (dt/2) * v1`, `p_new = p + dt * sample(p_mid)`.
    ///    Positions are clamped inside the domain; when a component
    ///    is clamped at a wall, that velocity component is zeroed
    ///    (the tangential component is kept).
    ///
    /// With projection disabled, grid velocities are not made
    /// divergence-free. A non-finite or non-positive `dt` makes the
    /// call a no-op.
    pub fn step(&mut self, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.projection_dt = dt;
        // 1) Scatter the particles to the grid and save what they gave it.
        self.scatter_particles_to_grid();
        let prev_u = self.u.clone();
        let prev_v = self.v.clone();

        // 2) Grid forces: gravity, then explicit viscosity diffusion.
        let gx = if self.gravity[0].is_finite() {
            self.gravity[0]
        } else {
            0.0
        };
        let gy = if self.gravity[1].is_finite() {
            self.gravity[1]
        } else {
            0.0
        };
        for face in &mut self.u {
            *face += dt * gx;
        }
        for face in &mut self.v {
            *face += dt * gy;
        }
        if self.viscosity.is_finite() && self.viscosity > 0.0 {
            let raw = self.viscosity * dt / (self.dx * self.dx);
            if raw.is_finite() && raw > 0.0 {
                let r = raw.clamp(0.0, 0.25);
                diffuse_array(&mut self.u, self.nx + 1, self.ny, r);
                diffuse_array(&mut self.v, self.nx, self.ny + 1, r);
            }
        }

        // 2b) Vorticity confinement (if enabled): Fedkiw force added
        //     to the faces before projection, so the projection below
        //     removes any divergence it introduces. A no-op unless
        //     vorticity_epsilon is finite and positive.
        if self.vorticity_epsilon.is_finite() && self.vorticity_epsilon > 0.0 {
            self.apply_vorticity_confinement(dt);
        }

        // 2c) CSF surface tension (if enabled): force density
        //     sigma*kappa*grad(phi_A) added as dt*f/rho_face before
        //     projection. A no-op unless multiphase is enabled and
        //     surface_tension is finite and positive (setting a
        //     positive sigma auto-enables multiphase).
        if self.multiphase && self.surface_tension.is_finite() && self.surface_tension > 0.0 {
            self.apply_surface_tension(dt);
        }

        // 2d) Nothing flows through the walls of the domain.
        for row in self.u.chunks_exact_mut(self.nx + 1) {
            row[0] = 0.0;
            row[self.nx] = 0.0;
        }
        let top = self.nx * self.ny;
        self.v[..self.nx].fill(0.0);
        self.v[top..].fill(0.0);

        // 3) Pressure projection of the grid velocities (if enabled),
        //    before the blend so the FLIP delta below is measured
        //    against the projected grid velocity.
        if self.projection_enabled {
            self.project_incompressible();
        }

        // 4) PIC/FLIP blend of the particle velocities.
        let delta_u: Vec<f64> = self
            .u
            .iter()
            .zip(&prev_u)
            .map(|(new, old)| new - old)
            .collect();
        let delta_v: Vec<f64> = self
            .v
            .iter()
            .zip(&prev_v)
            .map(|(new, old)| new - old)
            .collect();
        let alpha = clamp_finite(self.flip_alpha, 0.0, 1.0);
        for idx in 0..self.particles.len() {
            let position = self.particles[idx].position;
            let velocity = self.particles[idx].velocity;
            let grid_vel = self.sample_velocity(position);
            let delta_vel = sample_faces(&delta_u, &delta_v, self.nx, self.ny, self.dx, position);
            self.particles[idx].velocity = [
                (1.0 - alpha) * grid_vel[0] + alpha * (velocity[0] + delta_vel[0]),
                (1.0 - alpha) * grid_vel[1] + alpha * (velocity[1] + delta_vel[1]),
            ];
        }

        // 5) RK2-midpoint advection through the new grid velocity, with
        //    wall clamping (a clamped component has its velocity zeroed).
        let width = self.nx as f64 * self.dx;
        let height = self.ny as f64 * self.dx;
        for idx in 0..self.particles.len() {
            let start = self.particles[idx].position;
            let v1 = self.sample_velocity(start);
            let mid = [start[0] + 0.5 * dt * v1[0], start[1] + 0.5 * dt * v1[1]];
            let v2 = self.sample_velocity(mid);
            let mut next = [start[0] + dt * v2[0], start[1] + dt * v2[1]];
            if next[0] < 0.0 {
                next[0] = 0.0;
                self.particles[idx].velocity[0] = 0.0;
            } else if next[0] > width {
                next[0] = width;
                self.particles[idx].velocity[0] = 0.0;
            }
            if next[1] < 0.0 {
                next[1] = 0.0;
                self.particles[idx].velocity[1] = 0.0;
            } else if next[1] > height {
                next[1] = height;
                self.particles[idx].velocity[1] = 0.0;
            }
            self.particles[idx].position = next;
        }
    }

    /// Particle positions, in particle order.
    pub fn positions(&self) -> Vec<[f64; 2]> {
        self.particles.iter().map(|p| p.position).collect()
    }

    /// Particle velocities, in particle order.
    pub fn velocities(&self) -> Vec<[f64; 2]> {
        self.particles.iter().map(|p| p.velocity).collect()
    }

    /// X-face grid velocities (`(nx + 1) * ny` values, row-major).
    pub fn u_faces(&self) -> &[f64] {
        &self.u
    }

    /// Y-face grid velocities (`nx * (ny + 1)` values, row-major).
    pub fn v_faces(&self) -> &[f64] {
        &self.v
    }

    /// Cell pressures from the most recent projection, length
    /// `nx * ny` row-major (empty if no projection has run and the
    /// grid was resized by mutating the public fields): physical
    /// pressure in multiphase mode, scaled potential divided by
    /// the last step length otherwise; air cells are `0` in
    /// free-surface mode and the Neumann gauge is zero-mean. Zeros
    /// until the first projection.
    pub fn last_pressure(&self) -> &[f64] {
        &self.last_pressure
    }

    /// L2 norm of the cell divergence, `sqrt(sum(div_cell^2))` over
    /// all `nx * ny` cells, with
    /// `div_cell = ((u_R - u_L) + (v_T - v_B)) / dx` on the MAC faces
    /// (see the module documentation). Zero for a divergence-free
    /// (including uniform) grid velocity. Returns `NaN` if `dx` is not
    /// finite and positive or the face lengths do not match the MAC
    /// layout (possible only by mutating the public fields).
    pub fn divergence_l2(&self) -> f64 {
        if !self.dx.is_finite() || self.dx <= 0.0 {
            return f64::NAN;
        }
        if self.u.len() != (self.nx + 1) * self.ny || self.v.len() != self.nx * (self.ny + 1) {
            return f64::NAN;
        }
        cell_divergences(&self.u, &self.v, self.nx, self.ny, self.dx)
            .iter()
            .map(|div| div * div)
            .sum::<f64>()
            .sqrt()
    }

    /// Total particle kinetic energy `sum(0.5 * |v_p|^2)` at unit
    /// particle mass.
    pub fn kinetic_energy_particles(&self) -> f64 {
        self.particles
            .iter()
            .map(|p| 0.5 * (p.velocity[0] * p.velocity[0] + p.velocity[1] * p.velocity[1]))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn particle(position: [f64; 2], velocity: [f64; 2]) -> Particle {
        Particle { position, velocity }
    }

    #[test]
    fn uniform_translation_exact_pic_and_flip() {
        // No projection, since no uniform flow is possible in a closed box.
        // Uniform grid + uniform particle velocities: both the PIC sample
        // and the FLIP delta update reproduce the velocity exactly, and
        // RK2 advection through a constant field is exact, so after
        // 10 * 0.02 s the particles must have moved by (0.2, 0.1).
        for alpha in [0.0, 1.0] {
            let starts = [[0.25, 0.35], [0.4, 0.5], [0.55, 0.3]];
            let particles: Vec<Particle> = starts
                .iter()
                .map(|&position| particle(position, [1.0, 0.5]))
                .collect();
            let mut sim = PicFlip2d::with_projection(10, 10, 0.1, particles, alpha, false).unwrap();
            sim.set_uniform_grid_velocity(1.0, 0.5);
            for _ in 0..10 {
                sim.step(0.02);
            }
            for (p, start) in sim.particles.iter().zip(&starts) {
                let expected = [start[0] + 0.2, start[1] + 0.1];
                assert!(
                    (p.position[0] - expected[0]).abs() < 1e-9
                        && (p.position[1] - expected[1]).abs() < 1e-9,
                    "alpha={alpha}: position {:?} != expected {expected:?}",
                    p.position
                );
                assert!(
                    (p.velocity[0] - 1.0).abs() < 1e-9 && (p.velocity[1] - 0.5).abs() < 1e-9,
                    "alpha={alpha}: velocity {:?} drifted from (1, 0.5)",
                    p.velocity
                );
            }
        }
    }

    #[test]
    fn gravity_fall_mean_velocity() {
        // Tall domain (4 x 40 cells of 0.2 => 0.8 x 8) so the particles
        // fall ~0.5*g*t^2 = 4.9 units in 1 s without reaching the floor.
        // With a free surface nothing holds them up, so every particle must
        // reach vy ~= -9.81 * 1 s.
        let mut particles = Vec::new();
        for &x in &[0.2, 0.4, 0.6] {
            for &y in &[7.2, 7.5, 7.8] {
                particles.push(particle([x, y], [0.0, 0.0]));
            }
        }
        let mut sim = PicFlip2d::with_free_surface(4, 40, 0.2, particles, 0.5, true).unwrap();
        sim.gravity = [0.0, -9.81];
        sim.viscosity = 0.0;
        for _ in 0..100 {
            sim.step(0.01);
        }
        let mean_vy: f64 =
            sim.velocities().iter().map(|v| v[1]).sum::<f64>() / sim.particles.len() as f64;
        assert!(
            (mean_vy + 9.81).abs() < 0.15 * 9.81,
            "mean vy after 1 s of free fall: {mean_vy}, expected approx -9.81 within 15%"
        );
        // Still well inside the domain (no wall clamp interfered).
        assert!(sim.particles.iter().all(|p| p.position[1] > 1.0));
    }

    /// Vortex fixture shared by the PIC/FLIP dissipation comparison:
    /// particles on a half-cell lattice inside a disc, with a Gaussian
    /// swirl velocity `v = A * r_perp / sigma * exp(-r^2 / (2 sigma^2))`
    /// (core sigma = 5 cells, peak tangential speed `A * exp(-1/2)`).
    ///
    /// At unit scale the amplitude is deliberately gentle: pure FLIP
    /// stays stable and simply retains its energy, while PIC still
    /// dissipates the vortex through 300 scatter/interpolate
    /// transfers. Scaling the velocities by 5 (amplitude 0.25) is
    /// the vigorous case, in which pure FLIP must stay stable too.
    fn vortex_particles_with_scale(scale: f64) -> Vec<Particle> {
        let dx = 0.1;
        let centre = [0.8, 0.8];
        let sigma = 5.0 * dx;
        let amplitude = 0.05 * scale;
        let radius = 6.5 * dx;
        let spacing = 0.5 * dx;
        let mut particles = Vec::new();
        let mut k = -13_i32;
        while k <= 13 {
            let mut m = -13_i32;
            while m <= 13 {
                let position = [
                    centre[0] + k as f64 * spacing,
                    centre[1] + m as f64 * spacing,
                ];
                let rel = [position[0] - centre[0], position[1] - centre[1]];
                let r2 = rel[0] * rel[0] + rel[1] * rel[1];
                if r2 <= radius * radius {
                    let factor = amplitude / sigma * (-r2 / (2.0 * sigma * sigma)).exp();
                    particles.push(particle(position, [-rel[1] * factor, rel[0] * factor]));
                }
                m += 1;
            }
            k += 1;
        }
        particles
    }

    fn vortex_run(alpha: f64, scale: f64, projection: bool) -> (f64, f64) {
        let particles = vortex_particles_with_scale(scale);
        let mut sim =
            PicFlip2d::with_projection(16, 16, 0.1, particles, alpha, projection).unwrap();
        let initial = sim.kinetic_energy_particles();
        for _ in 0..300 {
            sim.step(0.01);
        }
        let retained = sim.kinetic_energy_particles();
        assert!(
            initial.is_finite() && retained.is_finite(),
            "non-finite vortex energy"
        );
        (initial, retained)
    }

    fn vortex_retained_energy(alpha: f64) -> (f64, f64) {
        vortex_run(alpha, 1.0, true)
    }

    #[test]
    fn flip_retains_more_energy_than_pic_in_vortex() {
        // No forces: PIC repeatedly averages particle velocities through
        // scatter + interpolation and dissipates the vortex, while FLIP
        // only adds the grid-velocity *change* to each particle and so
        // retains far more kinetic energy over 300 steps.
        let (e0_pic, e_pic) = vortex_retained_energy(0.0);
        let (e0_flip, e_flip) = vortex_retained_energy(1.0);
        assert!(
            e_flip > 1.5 * e_pic,
            "FLIP retained KE {e_flip} should exceed 1.5 * PIC retained KE {e_pic} (initial {e0_pic}; FLIP initial {e0_flip})"
        );
        // FLIP keeps its energy to a few percent, without a blow-up, and PIC
        // ends far below its own.
        assert!(
            (e_flip / e0_flip - 1.0).abs() < 0.05,
            "FLIP energy changed: {e0_flip} -> {e_flip}"
        );
        assert!(
            e_pic < 0.01 * e0_pic,
            "PIC barely dissipated: {e0_pic} -> {e_pic}"
        );
    }

    #[test]
    fn wall_clamp_keeps_particles_inside() {
        // Particle on the right wall moving outward, plus one on the
        // floor moving down: both must stay inside and lose the
        // outward velocity component.
        let particles = vec![
            particle([1.0, 0.5], [1.0, 0.0]),
            particle([0.5, 0.0], [0.0, -1.0]),
        ];
        // Pure PIC (alpha = 0): the constructor scatter already puts the
        // outward velocities on the grid. (With FLIP blending, the step
        // after a wall clamp would see a grid delta from the rescattered
        // zeroed velocity and rebound inward; that is the documented
        // simplified wall treatment, so this multi-step check uses PIC.)
        let mut sim = PicFlip2d::new(5, 5, 0.2, particles, 0.0).unwrap();
        for _ in 0..5 {
            sim.step(0.1);
        }
        for p in &sim.particles {
            assert!(
                (0.0..=1.0).contains(&p.position[0]),
                "x outside: {:?}",
                p.position
            );
            assert!(
                (0.0..=1.0).contains(&p.position[1]),
                "y outside: {:?}",
                p.position
            );
        }
        assert_eq!(sim.particles[0].position[0], 1.0);
        assert_eq!(sim.particles[0].velocity[0], 0.0);
        assert_eq!(sim.particles[1].position[1], 0.0);
        assert_eq!(sim.particles[1].velocity[1], 0.0);
    }

    fn filled(nx: usize, rows: usize, dx: f64) -> Vec<Particle> {
        let offsets = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
        (0..nx * rows)
            .flat_map(|cell| {
                offsets.map(|o| [(cell % nx) as f64 + o[0], (cell / nx) as f64 + o[1]])
            })
            .map(|p| particle(p.map(|x| x * dx), [0.0, 0.0]))
            .collect()
    }

    /// A Taylor-Green cell in a closed box solves the Euler equations, so each
    /// particle keeps following the initial flow field.
    #[test]
    fn steady_vortex_particles_keep_following_the_flow() {
        use std::f64::consts::PI;
        let flow = |p: [f64; 2]| {
            let [(sx, cx), (sy, cy)] = p.map(|x| (PI * x).sin_cos());
            [sx * cy, -cx * sy]
        };
        let n = 32;
        for (alpha, limit) in [(0.0, 0.25), (0.95, 0.1), (1.0, 0.1)] {
            let dx = 1.0 / n as f64;
            let mut particles = filled(n, n, dx);
            for p in &mut particles {
                p.velocity = flow(p.position);
            }
            let mut sim = PicFlip2d::new(n, n, dx, particles, alpha).unwrap();
            for _ in 0..2 * n {
                sim.step(0.5 * dx);
            }
            let (mut error, mut total) = (0.0, 0.0);
            for p in &sim.particles {
                let exact = flow(p.position);
                for (got, want) in p.velocity.iter().zip(exact) {
                    error += (got - want).powi(2);
                    total += want.powi(2);
                }
            }
            let relative = (error / total).sqrt();
            assert!(relative < limit, "alpha {alpha}: {relative}");
        }
    }

    /// Water at rest stays at rest, in an open pool and in a full tank.
    #[test]
    fn water_at_rest_does_not_sink_into_the_floor() {
        for (free_surface, rows) in [(true, 8), (false, 16)] {
            for alpha in [0.5, 0.95] {
                let particles = filled(16, rows, 0.1);
                let start: Vec<_> = particles.iter().map(|p| p.position).collect();
                let mut sim =
                    PicFlip2d::with_free_surface(16, 16, 0.1, particles, alpha, free_surface)
                        .unwrap();
                sim.gravity = [0.0, -9.81];
                for _ in 0..300 {
                    sim.step(0.01);
                }
                for (now, before) in sim.positions().iter().zip(&start) {
                    let moved = (now[0] - before[0]).hypot(now[1] - before[1]);
                    assert!(moved < 1e-3, "free surface {free_surface}: moved {moved}");
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let ok = vec![particle([0.05, 0.05], [0.0, 0.0])];
        assert!(matches!(
            PicFlip2d::new(0, 10, 0.1, ok.clone(), 0.5),
            Err(PicFlipError::InvalidInput(_))
        ));
        assert!(matches!(
            PicFlip2d::new(10, 10, 0.0, ok.clone(), 0.5),
            Err(PicFlipError::InvalidInput(_))
        ));
        assert!(matches!(
            PicFlip2d::new(10, 10, f64::NAN, ok.clone(), 0.5),
            Err(PicFlipError::InvalidInput(_))
        ));
        assert!(matches!(
            PicFlip2d::new(10, 10, 0.1, ok.clone(), 1.5),
            Err(PicFlipError::InvalidInput(_))
        ));
        assert!(matches!(
            PicFlip2d::new(10, 10, 0.1, vec![particle([2.0, 0.05], [0.0, 0.0])], 0.5),
            Err(PicFlipError::InvalidInput(_))
        ));
        assert!(matches!(
            PicFlip2d::new(
                10,
                10,
                0.1,
                vec![particle([0.05, 0.05], [f64::INFINITY, 0.0])],
                0.5
            ),
            Err(PicFlipError::InvalidInput(_))
        ));
    }

    #[test]
    fn sample_velocity_of_uniform_grid_is_uniform() {
        let particles = vec![particle([0.15, 0.15], [0.0, 0.0])];
        let sim = PicFlip2d::new(6, 6, 0.1, particles, 0.0).unwrap();
        let mut sim = sim;
        sim.set_uniform_grid_velocity(1.0, 0.5);
        for p in [[0.0, 0.0], [0.3, 0.25], [0.6, 0.6], [0.12, 0.59]] {
            let v = sim.sample_velocity(p);
            assert!(
                (v[0] - 1.0).abs() < 1e-12 && (v[1] - 0.5).abs() < 1e-12,
                "sample at {p:?} gave {v:?}"
            );
        }
        assert_eq!(sim.u_faces().len(), 7 * 6);
        assert_eq!(sim.v_faces().len(), 6 * 7);
    }

    #[test]
    fn uniform_flow_divergence_zero_before_and_after_projection() {
        // A uniform field is already divergence-free (zero pressure
        // gradient), so projection must leave it unchanged.
        let mut sim = PicFlip2d::new(10, 10, 0.1, Vec::new(), 0.5).unwrap();
        sim.set_uniform_grid_velocity(1.0, 0.5);
        let before = sim.divergence_l2();
        assert!(before < 1e-12, "uniform divergence before {before}");
        for _ in 0..5 {
            sim.project_incompressible();
        }
        let after = sim.divergence_l2();
        assert!(after < 1e-12, "uniform divergence after {after}");
        assert!(sim.u_faces().iter().all(|u| (*u - 1.0).abs() < 1e-12));
        assert!(sim.v_faces().iter().all(|v| (*v - 0.5).abs() < 1e-12));
        sim.project_incompressible();
        assert!(sim.divergence_l2() < 1e-12);
    }

    #[test]
    fn projection_reduces_sinusoidal_divergence_by_over_100x() {
        use std::f64::consts::PI;
        // Grid-only projection test: no particles, no forces, so one
        // step applies exactly one projection to the preset faces.
        // The sinusoidal face field has (numerically) zero wall
        // faces, hence zero net boundary flux and zero mean
        // divergence, so the Neumann projection can drive the cell
        // divergence to (near) zero rather than to a nonzero mean.
        let (nx, ny, dx) = (16_usize, 16_usize, 0.1);
        let mut sim = PicFlip2d::new(nx, ny, dx, Vec::new(), 0.0).unwrap();
        let mut u = vec![0.0; (nx + 1) * ny];
        for j in 0..ny {
            for i in 0..(nx + 1) {
                u[j * (nx + 1) + i] = (2.0 * PI * i as f64 / nx as f64).sin()
                    * (PI * (j as f64 + 0.5) / ny as f64).cos();
            }
        }
        let mut v = vec![0.0; nx * (ny + 1)];
        for j in 0..(ny + 1) {
            for i in 0..nx {
                v[j * nx + i] = -(PI * (i as f64 + 0.5) / nx as f64).cos()
                    * (2.0 * PI * j as f64 / ny as f64).sin();
            }
        }
        sim.set_face_velocities(&u, &v).unwrap();
        let before = sim.divergence_l2();
        assert!(
            before > 1.0,
            "preset field should be strongly divergent, got {before}"
        );
        sim.step(0.01);
        let after = sim.divergence_l2();
        assert!(
            after.is_finite() && after * 100.0 < before,
            "divergence should drop by more than 100x: {before} -> {after}"
        );
    }

    #[test]
    fn projection_constructor_setter_and_face_helper() {
        let mut sim = PicFlip2d::new(4, 4, 0.1, Vec::new(), 0.5).unwrap();
        assert!(sim.projection_enabled, "new() defaults to projection on");
        sim.set_projection_enabled(false);
        assert!(!sim.projection_enabled);
        sim.set_projection_enabled(true);
        assert!(sim.projection_enabled);
        let mut off = PicFlip2d::with_projection(4, 4, 0.1, Vec::new(), 0.5, false).unwrap();
        assert!(!off.projection_enabled);
        assert!(matches!(
            off.set_face_velocities(&[0.0], &[0.0]),
            Err(PicFlipError::InvalidInput(_))
        ));
        sim.set_face_velocities(&[0.25; 20], &[-0.5; 20]).unwrap();
        assert!(sim.u_faces().iter().all(|u| *u == 0.25));
        assert!(sim.v_faces().iter().all(|v| *v == -0.5));
    }

    #[test]
    fn vigorous_vortex_keeps_its_energy() {
        // Five times the gentle fixture amplitude. Pure FLIP keeps the
        // energy to a few percent with or without the projection.
        for projection in [true, false] {
            let (initial, retained) = vortex_run(1.0, 5.0, projection);
            assert!(
                (retained / initial - 1.0).abs() < 0.05,
                "vigorous FLIP KE {initial} -> {retained}"
            );
        }
    }

    fn pool_particles(
        nx: usize,
        fill_rows: usize,
        dx: f64,
        vel: impl Fn(f64, f64) -> [f64; 2],
    ) -> Vec<Particle> {
        let mut ps = Vec::new();
        for j in 0..fill_rows {
            for i in 0..nx {
                for &oy in &[0.25_f64, 0.75] {
                    for &ox in &[0.25_f64, 0.75] {
                        let x = (i as f64 + ox) * dx;
                        let y = (j as f64 + oy) * dx;
                        ps.push(particle([x, y], vel(x, y)));
                    }
                }
            }
        }
        ps
    }

    fn liquid_divergence_l2(sim: &PicFlip2d) -> f64 {
        let liquid = sim.liquid_cells();
        let divs = cell_divergences(&sim.u, &sim.v, sim.nx, sim.ny, sim.dx);
        liquid
            .iter()
            .zip(&divs)
            .filter_map(|(&l, d)| if l { Some(d * d) } else { None })
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn free_surface_classification() {
        // One particle in cell (0, 0) of a 5x5 grid: that cell is
        // liquid, the far corner cell is air, and the occupied cell
        // is a free-surface cell (its in-domain neighbours are air).
        let sim = PicFlip2d::new(5, 5, 0.2, vec![particle([0.1, 0.1], [0.0, 0.0])], 0.5).unwrap();
        let liquid = sim.liquid_cells();
        assert_eq!(liquid.len(), 25);
        assert!(liquid[0], "occupied cell must be liquid");
        assert!(!liquid[24], "far corner cell must be air");
        assert!(!liquid[12], "empty centre cell must be air");
        assert!(sim.is_free_surface_cell(0));
        assert!(
            !sim.is_free_surface_cell(24),
            "air is not a free-surface cell"
        );
        assert!(!sim.is_free_surface_cell(999), "out of range is false");
        // A 3x3 liquid block: the centre cell is surrounded by liquid
        // (not a free-surface cell); a block corner touches air.
        let mut ps = Vec::new();
        for j in 1..=3_usize {
            for i in 1..=3_usize {
                ps.push(particle(
                    [(i as f64 + 0.5) * 0.2, (j as f64 + 0.5) * 0.2],
                    [0.0, 0.0],
                ));
            }
        }
        let block = PicFlip2d::new(5, 5, 0.2, ps, 0.5).unwrap();
        assert!(block.liquid_cells()[12], "block centre is liquid");
        assert!(
            !block.is_free_surface_cell(12),
            "surrounded centre is not free-surface"
        );
        assert!(
            block.is_free_surface_cell(6),
            "block corner (1,1) touches air"
        );
    }

    #[test]
    fn free_surface_and_vorticity_defaults_and_setters() {
        // Both features default off (free_surface false,
        // vorticity_epsilon 0) so the original pipeline is unchanged.
        let mut sim = PicFlip2d::new(4, 4, 0.1, Vec::new(), 0.5).unwrap();
        assert!(!sim.free_surface);
        assert_eq!(sim.vorticity_epsilon, 0.0);
        sim.set_free_surface(true);
        assert!(sim.free_surface);
        sim.set_vorticity_confinement(2.5);
        assert_eq!(sim.vorticity_epsilon, 2.5);
        sim.set_vorticity_confinement(f64::NAN);
        assert_eq!(
            sim.vorticity_epsilon, 0.0,
            "non-finite epsilon stores as off"
        );
        let on = PicFlip2d::with_free_surface(4, 4, 0.1, Vec::new(), 0.5, true).unwrap();
        assert!(on.free_surface);
        let off = PicFlip2d::with_free_surface(4, 4, 0.1, Vec::new(), 0.5, false).unwrap();
        assert!(!off.free_surface);
    }

    #[test]
    fn free_surface_static_pool_stays_bounded() {
        // Particles fill the lower half of a 16x16 tank at rest with
        // gravity on and the free-surface projection active. The
        // tank must not explode: after 100 steps every particle is
        // still inside, the mean particle speed stays small, and the
        // divergence over liquid cells (the cells the packed solve
        // constrains; air cells are unconstrained by design) stays
        // near zero.
        let ps = pool_particles(16, 8, 0.1, |_, _| [0.0, 0.0]);
        let mut sim = PicFlip2d::with_free_surface(16, 16, 0.1, ps, 0.5, true).unwrap();
        sim.gravity = [0.0, -9.81];
        for _ in 0..100 {
            sim.step(0.002);
        }
        for pos in sim.positions() {
            assert!(
                (0.0..=1.6).contains(&pos[0]) && (0.0..=1.6).contains(&pos[1]),
                "particle left the domain: {pos:?}"
            );
        }
        let speeds: Vec<f64> = sim
            .velocities()
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt())
            .collect();
        let mean_speed = speeds.iter().sum::<f64>() / speeds.len() as f64;
        assert!(
            mean_speed.is_finite() && mean_speed < 0.05,
            "static pool mean speed {mean_speed} should stay below 0.05"
        );
        let div_liquid = liquid_divergence_l2(&sim);
        assert!(
            div_liquid.is_finite() && div_liquid < 0.01,
            "liquid-cell divergence L2 {div_liquid} should be near zero"
        );
        let max_y = sim.positions().iter().map(|p| p[1]).fold(0.0_f64, f64::max);
        assert!(
            max_y > 0.6,
            "pool surface collapsed: max y {max_y} (initial 0.8)"
        );
    }

    #[test]
    fn free_surface_slosh_rises_and_stays_bounded() {
        // Lower tank (8 of 20 rows filled, surface at y = 0.8) with an
        // initial horizontal shear vx = 3 * y / surface: the surface
        // jet reaches the right wall and piles up, so some particles
        // must rise more than 2 cells above the initial surface line
        // during 300 steps, while the particle kinetic energy stays
        // finite and below 5x its initial value (measured: KE ratio
        // approx 0.002, peak rise approx 2.9 cells).
        let surface = 0.8_f64;
        let ps = pool_particles(8, 8, 0.1, |_x, y| [3.0 * (y / surface), 0.0]);
        let mut sim = PicFlip2d::with_free_surface(8, 20, 0.1, ps, 0.5, true).unwrap();
        sim.gravity = [0.0, -9.81];
        let ke_initial = sim.kinetic_energy_particles();
        assert!(ke_initial > 0.0);
        let mut max_y = surface;
        for _ in 0..300 {
            sim.step(0.01);
            max_y = max_y.max(sim.positions().iter().map(|p| p[1]).fold(0.0_f64, f64::max));
        }
        let ke_final = sim.kinetic_energy_particles();
        assert!(
            ke_final.is_finite() && ke_final < 5.0 * ke_initial,
            "sloshing KE {ke_initial} -> {ke_final} should stay bounded below 5x"
        );
        assert!(
            max_y > surface + 2.0 * 0.1,
            "surface should rise more than 2 cells above {surface}: peak max y {max_y}"
        );
    }

    #[test]
    fn vorticity_confinement_retains_more_vortex_energy() {
        // Gentle vortex fixture (see vortex_particles_with_scale),
        // PIC/FLIP blend 0.5, 300 steps: without confinement the
        // scatter/interpolate transfers dissipate almost all KE
        // (measured retained approx 2% of initial); with
        // epsilon = 2 the Fedkiw force f = eps*h*(N x omega),
        // N = grad|omega|/|grad|omega|| (applied before projection),
        // retains measurably more (measured approx 25x the
        // unconfined retained KE, approx 46% of initial,
        // i.e. confinement counteracts dissipation here without
        // net energy gain at this epsilon). The sign follows
        // Fedkiw et al.: with omega = (0, 0, w) the force is
        // eps*h*w*(N_y, -N_x), perpendicular to grad|omega|; a
        // flipped sign would dissipate faster than the baseline,
        // which this measurement rules out.
        let run = |epsilon: f64| -> (f64, f64) {
            let ps = vortex_particles_with_scale(1.0);
            let mut sim = PicFlip2d::new(16, 16, 0.1, ps, 0.5).unwrap();
            sim.set_vorticity_confinement(epsilon);
            let ke_initial = sim.kinetic_energy_particles();
            for _ in 0..300 {
                sim.step(0.01);
            }
            let ke_final = sim.kinetic_energy_particles();
            assert!(
                ke_initial.is_finite() && ke_final.is_finite(),
                "non-finite KE at epsilon={epsilon}"
            );
            (ke_initial, ke_final)
        };
        let (ke_initial, unconfined) = run(0.0);
        let (_, confined) = run(2.0);
        assert!(
            confined > 1.2 * unconfined,
            "confined retained KE {confined} should exceed 1.2x unconfined {unconfined} (initial {ke_initial})"
        );
        assert!(
            confined < ke_initial,
            "confined KE {confined} still dissipates vs initial {ke_initial} at epsilon=2"
        );
    }

    /// Particles at rest on a 2x2-per-cell lattice filling every
    /// cell, with phases chosen by particle position.
    fn filled_grid_particles(
        nx: usize,
        ny: usize,
        dx: f64,
        phase_at: impl Fn([f64; 2]) -> Phase,
    ) -> (Vec<Particle>, Vec<Phase>) {
        let mut particles = Vec::new();
        let mut phases = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                for &oy in &[0.25_f64, 0.75] {
                    for &ox in &[0.25_f64, 0.75] {
                        let position = [(i as f64 + ox) * dx, (j as f64 + oy) * dx];
                        phases.push(phase_at(position));
                        particles.push(particle(position, [0.0, 0.0]));
                    }
                }
            }
        }
        (particles, phases)
    }

    #[test]
    fn multiphase_defaults_density_field_and_validation() {
        // 4x4 grid, dx=0.1: left half phase A, right half phase B,
        // 4 particles per cell. With rho_a=2, rho_b=3 the diagnostic
        // density_field is counts*rho/dx^2: 4*2/0.01=800 on the left
        // and 4*3/0.01=1200 on the right.
        let (particles, phases) =
            filled_grid_particles(
                4,
                4,
                0.1,
                |pos| {
                    if pos[0] < 0.2 { Phase::A } else { Phase::B }
                },
            );
        let mut sim = PicFlip2d::new(4, 4, 0.1, particles, 0.5).unwrap();
        assert!(!sim.multiphase, "multiphase defaults off");
        assert_eq!(sim.surface_tension, 0.0, "surface tension defaults off");
        assert_eq!(sim.phase_densities(), (1.0, 1.0));
        assert!(
            sim.particle_phases().iter().all(|p| *p == Phase::A),
            "new() defaults every particle to Phase::A"
        );
        assert_eq!(sim.last_pressure().len(), 16);
        assert!(sim.last_pressure().iter().all(|p| *p == 0.0));
        sim.set_phase_densities(2.0, 3.0).unwrap();
        assert_eq!(sim.phase_densities(), (2.0, 3.0));
        for (a, b) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
        ] {
            assert!(
                matches!(
                    sim.set_phase_densities(a, b),
                    Err(PicFlipError::InvalidInput(_))
                ),
                "densities {a}/{b} must be rejected"
            );
        }
        assert_eq!(
            sim.phase_densities(),
            (2.0, 3.0),
            "rejected densities leave the stored values unchanged"
        );
        assert!(matches!(
            sim.set_particle_phases(&[Phase::A]),
            Err(PicFlipError::InvalidInput(_))
        ));
        sim.set_particle_phases(&phases).unwrap();
        assert_eq!(sim.particle_phases(), phases.as_slice());
        let density = sim.density_field();
        assert_eq!(density.len(), 16);
        for j in 0..4 {
            for i in 0..4 {
                let expected = if i < 2 { 800.0 } else { 1200.0 };
                let got = density[j * 4 + i];
                assert!(
                    (got - expected).abs() < 1e-9 * expected,
                    "cell ({i},{j}) density {got} != counts*rho/dx^2 = {expected}"
                );
            }
        }
        sim.set_multiphase(true);
        assert!(sim.multiphase);
        sim.set_surface_tension(0.25);
        assert_eq!(sim.surface_tension, 0.25);
        assert!(sim.multiphase);
        sim.set_surface_tension(0.0);
        assert_eq!(sim.surface_tension, 0.0);
        assert!(
            sim.multiphase,
            "sigma=0 disables the force but leaves multiphase as set"
        );
        sim.set_surface_tension(f64::NAN);
        assert_eq!(sim.surface_tension, 0.0, "non-finite sigma stores as off");
    }

    #[test]
    fn multiphase_projection_reduces_divergence() {
        use std::f64::consts::PI;
        // Prescribed divergent sinusoidal faces (zero wall faces, as
        // in the legacy projection test) on a left-A/right-B grid
        // with density ratio 10: the harmonic-weighted projection
        // must still drive the divergence to near zero.
        let (nx, ny, dx) = (16_usize, 16_usize, 0.1);
        let (particles, phases) =
            filled_grid_particles(
                nx,
                ny,
                dx,
                |pos| {
                    if pos[0] < 0.8 { Phase::A } else { Phase::B }
                },
            );
        let mut sim = PicFlip2d::new(nx, ny, dx, particles, 0.0).unwrap();
        sim.set_particle_phases(&phases).unwrap();
        sim.set_phase_densities(1.0, 10.0).unwrap();
        sim.set_multiphase(true);
        let mut u = vec![0.0; (nx + 1) * ny];
        for j in 0..ny {
            for i in 0..(nx + 1) {
                u[j * (nx + 1) + i] = (2.0 * PI * i as f64 / nx as f64).sin()
                    * (PI * (j as f64 + 0.5) / ny as f64).cos();
            }
        }
        let mut v = vec![0.0; nx * (ny + 1)];
        for j in 0..(ny + 1) {
            for i in 0..nx {
                v[j * nx + i] = -(PI * (i as f64 + 0.5) / nx as f64).cos()
                    * (2.0 * PI * j as f64 / ny as f64).sin();
            }
        }
        sim.set_face_velocities(&u, &v).unwrap();
        let before = sim.divergence_l2();
        assert!(
            before > 1.0,
            "preset field should be divergent, got {before}"
        );
        sim.project_incompressible();
        let after = sim.divergence_l2();
        assert!(
            after.is_finite() && after * 100.0 < before,
            "variable-density divergence should drop by more than 100x: {before} -> {after}"
        );
        assert_eq!(sim.last_pressure().len(), nx * ny);
        assert!(
            sim.last_pressure().iter().all(|p| p.is_finite()),
            "projected pressures must be finite"
        );
        assert!(
            sim.last_pressure().iter().any(|p| *p != 0.0),
            "projected pressures must be nonzero for a divergent field"
        );
    }

    #[test]
    fn young_laplace_droplet_pressure_jump() {
        // Phase-B droplet (radius R = 8 cells) in a phase-A
        // background filling a 32x32 grid (dx=0.1, domain 3.2) at
        // rest, equal densities, CSF sigma=0.8. Young-Laplace in 2D
        // predicts p_inside - p_outside = sigma/R = 1. MEASURED
        // Measured on this grid: jump = 0.948 vs sigma/R = 1.0
        // (ratio 0.948, about 5 percent low from CSF smearing and
        // the coarse curvature), inside the 25 percent bound.
        let (nx, ny, dx) = (32_usize, 32_usize, 0.1);
        let centre = [1.6_f64, 1.6_f64];
        let radius = 0.8_f64;
        let sigma = 0.8_f64;
        let (particles, phases) = filled_grid_particles(nx, ny, dx, |pos| {
            let rel = [pos[0] - centre[0], pos[1] - centre[1]];
            if rel[0] * rel[0] + rel[1] * rel[1] < radius * radius {
                Phase::B
            } else {
                Phase::A
            }
        });
        let mut sim = PicFlip2d::new(nx, ny, dx, particles, 0.0).unwrap();
        sim.set_particle_phases(&phases).unwrap();
        sim.set_phase_densities(1.0, 1.0).unwrap();
        sim.set_surface_tension(sigma);
        assert!(sim.multiphase, "positive sigma auto-enables multiphase");
        for _ in 0..10 {
            sim.step(0.005);
        }
        let pressure = sim.last_pressure();
        assert_eq!(pressure.len(), nx * ny);
        assert!(pressure.iter().all(|p| p.is_finite()));
        let cell = |i: usize, j: usize| pressure[j * nx + i];
        let centre_pressure = 0.25 * (cell(15, 15) + cell(16, 15) + cell(15, 16) + cell(16, 16));
        let far_pressure = 0.25 * (cell(0, 0) + cell(31, 0) + cell(0, 31) + cell(31, 31));
        let jump = centre_pressure - far_pressure;
        let expected = sigma / radius;
        assert!(
            (jump - expected).abs() < 0.25 * expected,
            "Young-Laplace jump measured {jump} (centre {centre_pressure} - far {far_pressure}) vs sigma/R = {expected} ({:.3} of expected)",
            jump / expected
        );
    }

    #[test]
    fn two_layer_hydrostatic_interface_stays() {
        // Lower pool (12 of 16 rows filled, air above) resting on
        // the floor: bottom 6 rows phase B (rho=2), next 6 rows
        // phase A (rho=1), gravity -9.81, free-surface projection
        // (Dirichlet pressure anchor at the surface) and no surface
        // tension. The variable-density pressure must balance
        // rho*g per layer, so each phase mean height drifts by
        // less than one cell over 200 steps at dt=0.002 and speeds
        // stay small. Measured: no drift and no speed.
        let (nx, ny, dx) = (16_usize, 16_usize, 0.1);
        let mut particles = Vec::new();
        let mut phases = Vec::new();
        for j in 0..12_usize {
            for i in 0..nx {
                for &oy in &[0.25_f64, 0.75] {
                    for &ox in &[0.25_f64, 0.75] {
                        let position = [(i as f64 + ox) * dx, (j as f64 + oy) * dx];
                        phases.push(if j < 6 { Phase::B } else { Phase::A });
                        particles.push(particle(position, [0.0, 0.0]));
                    }
                }
            }
        }
        let mean_y = |positions: &[[f64; 2]], phases: &[Phase], phase: Phase| -> f64 {
            let (sum, count) = positions
                .iter()
                .zip(phases)
                .filter(|(_, p)| **p == phase)
                .fold((0.0, 0_usize), |(s, c), (pos, _)| (s + pos[1], c + 1));
            sum / count as f64
        };
        let initial_positions: Vec<[f64; 2]> = particles.iter().map(|p| p.position).collect();
        let mean_y_a0 = mean_y(&initial_positions, &phases, Phase::A);
        let mean_y_b0 = mean_y(&initial_positions, &phases, Phase::B);
        let mut sim = PicFlip2d::with_free_surface(nx, ny, dx, particles, 0.5, true).unwrap();
        sim.set_particle_phases(&phases).unwrap();
        sim.set_phase_densities(1.0, 2.0).unwrap();
        sim.set_multiphase(true);
        sim.gravity = [0.0, -9.81];
        for _ in 0..200 {
            sim.step(0.002);
        }
        let final_positions = sim.positions();
        let drift_a = (mean_y(&final_positions, &phases, Phase::A) - mean_y_a0).abs();
        let drift_b = (mean_y(&final_positions, &phases, Phase::B) - mean_y_b0).abs();
        assert!(
            drift_a < dx && drift_b < dx,
            "hydrostatic interface drifted: phase A mean y moved {drift_a}, phase B moved {drift_b} (one cell = {dx})"
        );
        let speeds: Vec<f64> = sim
            .velocities()
            .iter()
            .map(|v| {
                assert!(v.iter().all(|c| c.is_finite()), "velocity finite");
                (v[0] * v[0] + v[1] * v[1]).sqrt()
            })
            .collect();
        let mean_speed = speeds.iter().sum::<f64>() / speeds.len() as f64;
        assert!(
            mean_speed.is_finite() && mean_speed < 0.1,
            "hydrostatic mean speed {mean_speed} should stay below 0.1"
        );
        for pos in &final_positions {
            assert!(
                (0.0..=1.6).contains(&pos[0]) && (0.0..=1.6).contains(&pos[1]),
                "particle left the domain: {pos:?}"
            );
        }
    }

    #[test]
    fn droplet_density_ratio_10_oscillation_bounded() {
        // Elliptical phase-B droplet (rho=10) in phase A (rho=1)
        // with sigma=0.5 and no gravity: surface tension drives a
        // shape oscillation. It must stay bounded (finite KE and
        // speeds, particles inside) over 200 steps at dt=0.002.
        // Measured: KE 0.19 (from 0), max speed 0.022, max particle
        // displacement 0.0063 - motion is real but strongly damped
        // at this density ratio and step size.
        let (nx, ny, dx) = (24_usize, 24_usize, 0.1);
        let centre = [1.2_f64, 1.2_f64];
        let (rx, ry) = (0.75_f64, 0.45_f64);
        let (particles, phases) = filled_grid_particles(nx, ny, dx, |pos| {
            let ex = (pos[0] - centre[0]) / rx;
            let ey = (pos[1] - centre[1]) / ry;
            if ex * ex + ey * ey < 1.0 {
                Phase::B
            } else {
                Phase::A
            }
        });
        let initial_positions: Vec<[f64; 2]> = particles.iter().map(|p| p.position).collect();
        let mut sim = PicFlip2d::new(nx, ny, dx, particles, 0.5).unwrap();
        sim.set_particle_phases(&phases).unwrap();
        sim.set_phase_densities(1.0, 10.0).unwrap();
        sim.set_surface_tension(0.5);
        for _ in 0..200 {
            sim.step(0.002);
        }
        let ke = sim.kinetic_energy_particles();
        assert!(ke.is_finite(), "droplet KE must stay finite, got {ke}");
        let mut max_speed = 0.0_f64;
        for v in sim.velocities() {
            assert!(v.iter().all(|c| c.is_finite()), "velocity finite");
            max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1]).sqrt());
        }
        assert!(
            max_speed < 3.0,
            "droplet oscillation speed bounded: max speed {max_speed}, KE {ke}"
        );
        let max_displacement = sim
            .positions()
            .iter()
            .zip(&initial_positions)
            .map(|(p, p0)| ((p[0] - p0[0]).powi(2) + (p[1] - p0[1]).powi(2)).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_displacement > 0.05 * dx,
            "surface tension should actually move the droplet (max displacement {max_displacement})"
        );
        for pos in sim.positions() {
            assert!(
                (0.0..=2.4).contains(&pos[0]) && (0.0..=2.4).contains(&pos[1]),
                "particle left the domain: {pos:?}"
            );
        }
    }

    #[test]
    fn multiphase_free_surface_combined_pool() {
        // Lower 8 rows filled (bottom 4 rows B/rho=2, next 4 rows
        // A/rho=1) in a 16x16 tank with free-surface Dirichlet
        // faces, multiphase projection and a small sigma: the
        // combined packed weighted solve must keep the pool
        // bounded and near-incompressible over liquid cells.
        let dx = 0.1_f64;
        let mut particles = Vec::new();
        let mut phases = Vec::new();
        for j in 0..8_usize {
            for i in 0..16_usize {
                for &oy in &[0.25_f64, 0.75] {
                    for &ox in &[0.25_f64, 0.75] {
                        let position = [(i as f64 + ox) * dx, (j as f64 + oy) * dx];
                        phases.push(if j < 4 { Phase::B } else { Phase::A });
                        particles.push(particle(position, [0.0, 0.0]));
                    }
                }
            }
        }
        let mut sim = PicFlip2d::with_free_surface(16, 16, dx, particles, 0.5, true).unwrap();
        sim.set_particle_phases(&phases).unwrap();
        sim.set_phase_densities(1.0, 2.0).unwrap();
        sim.set_surface_tension(0.05);
        sim.gravity = [0.0, -9.81];
        for _ in 0..100 {
            sim.step(0.002);
        }
        for pos in sim.positions() {
            assert!(
                (0.0..=1.6).contains(&pos[0]) && (0.0..=1.6).contains(&pos[1]),
                "particle left the domain: {pos:?}"
            );
        }
        let speeds: Vec<f64> = sim
            .velocities()
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt())
            .collect();
        let mean_speed = speeds.iter().sum::<f64>() / speeds.len() as f64;
        assert!(
            mean_speed.is_finite() && mean_speed < 0.1,
            "combined pool mean speed {mean_speed} should stay below 0.1"
        );
        let div_liquid = liquid_divergence_l2(&sim);
        assert!(
            div_liquid.is_finite() && div_liquid < 0.01,
            "combined pool liquid divergence L2 {div_liquid} should be near zero"
        );
    }
}
