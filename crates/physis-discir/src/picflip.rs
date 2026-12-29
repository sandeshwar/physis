//! Two-dimensional PIC/FLIP fluid on a staggered MAC grid (simplified).
//!
//! # Scope and simplified physics
//!
//! This is a deliberately small particle-in-cell / FLIP slice, not a
//! complete incompressible-flow solver:
//!
//! - There is **no pressure projection** in this slice. The grid velocity
//!   is therefore *not* made divergence-free and incompressibility is
//!   not enforced. Adding a pressure Poisson solve is the documented
//!   next step for a faithful FLIP/APIC-style incompressible solver.
//! - The only grid forces are gravity and explicit viscosity (velocity
//!   diffusion on the staggered faces). There is no density/pressure
//!   equation of state, no surface tension, and no solid geometry other
//!   than the rectangular domain walls (see [`PicFlip2d::step`]).
//! - Particles are equal-weight, unit-mass tracers. Density is not
//!   tracked, so the particle-to-grid scatter weights a particle purely
//!   by its bilinear stencil weight, not by a sampled density.
//!
//! The time step performs, in order: particle-to-grid scatter (PIC
//! transfer), grid forces, a PIC/FLIP blend of the particle-velocity
//! update, and RK2-midpoint particle advection through the new grid
//! velocity. See [`PicFlip2d::step`] for the exact formulas.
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
/// (both default to zero) and call [`PicFlip2d::step`] repeatedly.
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

impl PicFlip2d {
    /// Create a solver state.
    ///
    /// The grid velocities start as the particle-to-grid scatter of the
    /// initial particle velocities (faces receiving no particle weight
    /// start at `0`), so the grid and the particles are consistent for
    /// a first FLIP step; use [`PicFlip2d::set_uniform_grid_velocity`]
    /// or [`PicFlip2d::scatter_particles_to_grid`] to re-initialise the
    /// grid afterwards. `gravity` starts at `[0, 0]` and `viscosity` at
    /// `0`; set the public fields before stepping.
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
        };
        sim.scatter_particles_to_grid();
        Ok(sim)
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
    ///    A non-positive `viscosity` disables diffusion.
    /// 3. **PIC/FLIP blend.** With `delta = new_grid - prev_grid`,
    ///    each particle velocity becomes
    ///    `(1 - alpha) * sample(new_grid) + alpha * (v_p + sample(delta))`,
    ///    both samples bilinear at the particle position.
    /// 4. **Advection.** Particles move by RK2 midpoint through the
    ///    new grid velocity: `v1 = sample(p)`,
    ///    `p_mid = p + (dt/2) * v1`, `p_new = p + dt * sample(p_mid)`.
    ///    Positions are clamped inside the domain; when a component
    ///    is clamped at a wall, that velocity component is zeroed
    ///    (the tangential component is kept).
    ///
    /// There is no pressure projection: grid velocities are not made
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

        // 3) PIC/FLIP blend of the particle velocities.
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

        // 4) RK2-midpoint advection through the new grid velocity, with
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
    /// The amplitude is deliberately gentle: pure FLIP without a
    /// pressure projection amplifies divergent grid noise and blows up
    /// at vigorous amplitudes over 300 steps, whereas at this amplitude
    /// it stays stable and simply retains its energy, while PIC still
    /// dissipates the vortex through 300 scatter/interpolate transfers.
    fn vortex_particles() -> Vec<Particle> {
        let dx = 0.1;
        let centre = [0.8, 0.8];
        let sigma = 5.0 * dx;
        let amplitude = 0.05;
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

    fn vortex_retained_energy(alpha: f64) -> (f64, f64) {
        let particles = vortex_particles();
        let mut sim = PicFlip2d::new(16, 16, 0.1, particles, alpha).unwrap();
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
}
