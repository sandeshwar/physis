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
//! - The only grid forces are gravity and explicit viscosity (velocity
//!   diffusion on the staggered faces). There is no density/pressure
//!   equation of state, no surface tension, and no solid geometry other
//!   than the rectangular domain walls (see [`PicFlip2d::step`]).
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
//! - Particles are equal-weight, unit-mass tracers. Density is not
//!   tracked, so the particle-to-grid scatter weights a particle purely
//!   by its bilinear stencil weight, not by a sampled density.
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

impl PicFlip2d {
    /// Create a solver state.
    ///
    /// The grid velocities start as the particle-to-grid scatter of the
    /// initial particle velocities (faces receiving no particle weight
    /// start at `0`), so the grid and the particles are consistent for
    /// a first FLIP step; use [`PicFlip2d::set_uniform_grid_velocity`]
    /// or [`PicFlip2d::scatter_particles_to_grid`] to re-initialise the
    /// grid afterwards. `gravity` starts at `[0, 0]`, `viscosity` at
    /// `0`, `free_surface` at `false`, `vorticity_epsilon` at `0`, and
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
    pub fn project_incompressible(&mut self) {
        if self.nx == 0 || self.ny == 0 || !self.dx.is_finite() || self.dx <= 0.0 {
            return;
        }
        if self.u.len() != (self.nx + 1) * self.ny || self.v.len() != self.nx * (self.ny + 1) {
            return;
        }
        let divergences = cell_divergences(&self.u, &self.v, self.nx, self.ny, self.dx);
        if self.free_surface {
            self.project_free_surface(&divergences);
            return;
        }
        let rhs: Vec<f64> = divergences
            .iter()
            .map(|div| -div * self.dx * self.dx)
            .collect();
        let phi = solve_pressure_cg(&rhs, self.nx, self.ny);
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
    fn project_free_surface(&mut self, divergences: &[f64]) {
        let liquid = self.liquid_cells();
        if liquid.len() != self.nx * self.ny {
            return;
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
            return;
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
    }

    /// Advance the state by `dt`.
    ///
    /// 1. **Particle-to-grid.** The previous grid velocity is saved,
    ///    then particle velocities are scattered to the faces
    ///    (weighted average per face; faces with zero weight keep
    ///    their previous velocity) via
    ///    [`scatter_particles_to_grid`](PicFlip2d::scatter_particles_to_grid).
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
    ///    The full step order is therefore: scatter, grid forces
    ///    (gravity, viscosity), vorticity confinement, pressure
    ///    projection, PIC/FLIP blend, advection.
    /// 3. **Pressure projection.** When projection is enabled, the
    ///    face velocities are projected to divergence-free form via
    ///    [`project_incompressible`](PicFlip2d::project_incompressible)
    ///    (see the module documentation), so the grid velocity used
    ///    for the blend and advection below — and hence the FLIP
    ///    delta, which is measured against the saved previous grid
    ///    velocity — is the projected one.
    /// 4. **PIC/FLIP blend.** With `delta = new_grid - prev_grid`,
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
        // 1) Save the previous grid velocity, then scatter particles to it.
        let prev_u = self.u.clone();
        let prev_v = self.v.clone();
        self.scatter_particles_to_grid();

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
            let mut sim = PicFlip2d::new(10, 10, 0.1, particles, alpha).unwrap();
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
        // With zero viscosity the grid velocity stays spatially uniform,
        // so every particle must reach vy ~= -9.81 * 1 s.
        let mut particles = Vec::new();
        for &x in &[0.2, 0.4, 0.6] {
            for &y in &[7.2, 7.5, 7.8] {
                particles.push(particle([x, y], [0.0, 0.0]));
            }
        }
        let mut sim = PicFlip2d::new(4, 40, 0.2, particles, 0.5).unwrap();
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
    /// the vigorous case used by the projection test: unprojected
    /// pure FLIP amplifies divergent grid noise and blows up there
    /// over 300 steps, whereas the projected run stays bounded.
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
        // Both energies are physical dissipations here, not a FLIP blow-up:
        // FLIP ends below its initial energy and PIC far below its own.
        assert!(
            e_flip < e0_flip,
            "FLIP gained energy: {e0_flip} -> {e_flip}"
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
        // Empty particle list: step is a grid-only projection, and a
        // uniform field is already divergence-free (zero pressure
        // gradient), so projection must leave it unchanged.
        let mut sim = PicFlip2d::new(10, 10, 0.1, Vec::new(), 0.5).unwrap();
        sim.set_uniform_grid_velocity(1.0, 0.5);
        let before = sim.divergence_l2();
        assert!(before < 1e-12, "uniform divergence before {before}");
        for _ in 0..5 {
            sim.step(0.01);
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
    fn vigorous_vortex_with_projection_is_bounded() {
        // Five times the gentle fixture amplitude: unprojected pure
        // FLIP amplifies divergent grid noise and blows up over
        // 300 steps at this amplitude (see the fixture comment),
        // whereas the projected grid velocity stays bounded.
        let (initial, retained) = vortex_run(1.0, 5.0, true);
        assert!(
            initial > 0.0 && retained < 5.0 * initial,
            "vigorous projected FLIP KE {initial} -> {retained} should stay below 5x initial"
        );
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
        // near zero. dt = 0.002 is used because this solver's
        // homogeneous-Neumann walls leave wall faces uncorrected, so
        // the residual gravity drift is O(g*dt) per step (measured
        // mean speed approx 0.03 at this dt, approx 0.12 at dt=0.01) -
        // the assertion guards boundedness, not exact rest.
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
        // (measured retained approx 0.06% of initial); with
        // epsilon = 2 the Fedkiw force f = eps*h*(N x omega),
        // N = grad|omega|/|grad|omega|| (applied before projection),
        // retains measurably more (measured approx 35x the
        // unconfined retained KE, still only approx 2% of initial,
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
}
