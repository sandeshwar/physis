//! Centered fluxes on the velocity control volumes of a periodic MAC grid.

use super::{
    FlowAngularImpulse, FlowBounds, FlowError, FlowImpulse, FlowStep, IncompressibleFlow,
    boundary_momentum_flux, momentum, pressure,
};
use crate::field::FaceVector2D;
use crate::grid::Bounds;
use crate::timestep::CflControl;

impl IncompressibleFlow {
    /// Advances a smooth, doubly periodic flow with centered momentum fluxes,
    /// explicit viscosity and a pressure projection at every SSPRK3 stage.
    ///
    /// Centering preserves the semi-discrete kinetic energy of a divergence-free
    /// inviscid field. It has no limiter, so sharp fronts must be resolved.
    /// The requested step is clamped by the same CFL control as [Self::step].
    /// [Self::pressure] stores the physical pressure from the last stage.
    /// The reported residual is the worst across stages and the iteration
    /// count sums any CG refinement work after the direct periodic solves.
    ///
    /// # Errors
    ///
    /// Requires periodic bounds on both axes and supports only finite uniform
    /// body acceleration. Rejects invalid time steps and failed projections.
    /// Errors leave the state unchanged.
    pub fn step_periodic_centered(
        &mut self,
        cfl: &CflControl,
        dt_requested: f64,
    ) -> Result<FlowStep, FlowError> {
        let config = self.config;
        if config.bounds != FlowBounds::periodic()
            || config.buoyancy.is_some()
            || config.brinkman.is_some()
            || !config.body_force.iter().all(|a| a.is_finite())
        {
            return Err(FlowError::UnsupportedCenteredFlow);
        }
        let dt = self.clamp_dt(cfl, dt_requested)?;
        let next_time = self.time + dt;
        if !next_time.is_finite() {
            return Err(FlowError::NonFiniteState);
        }
        if next_time <= self.time || dt * 0.25 == 0.0 {
            return Err(FlowError::NonPositiveDt);
        }
        let grid = &self.grid;
        let mut velocity = self.velocity.clone();
        let mut pressure = self.pressure.clone();
        let mut pressure_iterations = 0;
        let mut pressure_residual: f64 = 0.0;
        let mut angular_impulse = FlowAngularImpulse::default();

        // Each stage is (1-b) u0 + b (u + dt F(u)). The contribution of
        // each F to the final impulse is its RK weight, not the stage blend b.
        for (blend, weight) in [(1.0, 1.0 / 6.0), (0.25, 1.0 / 6.0), (2.0 / 3.0, 2.0 / 3.0)] {
            let mut next =
                self.centered_prediction(&velocity, dt, blend, weight, &mut angular_impulse);
            let stage_dt = blend * dt;
            let mut rhs = next.divergence();
            for (i, j) in grid.iter_cells() {
                rhs.set_value(i, j, -rhs.value(i as isize, j as isize) / stage_dt);
            }
            let solution = pressure::solve_periodic(
                &rhs,
                config.pressure_tolerance,
                config.pressure_max_iterations,
            );
            if !solution.residual.is_finite()
                || !(0.0..=config.pressure_tolerance).contains(&solution.residual)
            {
                return Err(FlowError::PressureFailed {
                    iterations: solution.iterations,
                    residual: solution.residual,
                });
            }
            pressure_iterations += solution.iterations;
            pressure_residual = pressure_residual.max(solution.residual);
            pressure = solution.pressure;
            let gradient = pressure.gradient();
            next.x.axpy(-stage_dt, &gradient.x);
            next.y.axpy(-stage_dt, &gradient.y);
            momentum::enforce_projected_bounds(&mut next.x, &mut next.y, grid, self.walls());
            if !next.max_speed().is_finite() {
                return Err(FlowError::NonFiniteState);
            }
            velocity = next;
        }

        let rho = config.density;
        for (i, j) in grid.iter_cells() {
            pressure.set_value(i, j, rho * pressure.value(i as isize, j as isize));
        }
        pressure.apply_boundary();
        velocity.apply_boundary();
        // The advective, pressure and diffusion terms telescope on a periodic
        // grid. The pressure gradient also has zero moment along each row and
        // column because its lever arm is constant in that direction.
        let mass = rho * grid.volume() * (grid.nx() * grid.ny()) as f64;
        let impulse = FlowImpulse {
            body: config.body_force.map(|a| mass * a * dt),
            ..FlowImpulse::default()
        };
        let (inflow, outflow) =
            boundary_momentum_flux(&velocity.x, &velocity.y, grid, config.bounds, rho, dt);
        let max_divergence = velocity.divergence().max_abs();
        if !max_divergence.is_finite() || max_divergence > config.divergence_tolerance {
            return Err(FlowError::DivergenceExceeded {
                max_divergence,
                tolerance: config.divergence_tolerance,
            });
        }
        let step = FlowStep {
            dt,
            pressure_iterations,
            pressure_residual,
            max_divergence,
            courant: self.courant(&self.velocity.x, &self.velocity.y, dt, cfl),
            max_speed: velocity.max_speed(),
            slip_speed: 0.0,
            impulse,
            angular_impulse,
            penalty_torque: 0.0,
            body_pressure_impulse: [0.0; 2],
            inflow,
            outflow,
        };
        if !pressure.max_abs().is_finite() || !step.max_divergence.is_finite() {
            return Err(FlowError::NonFiniteState);
        }
        self.velocity = velocity;
        self.pressure = pressure;
        self.time = next_time;
        Ok(step)
    }

    fn centered_prediction(
        &self,
        velocity: &FaceVector2D,
        dt: f64,
        blend: f64,
        weight: f64,
        angular: &mut FlowAngularImpulse,
    ) -> FaceVector2D {
        let grid = &self.grid;
        let (nx, ny) = (grid.nx(), grid.ny());
        let (dx, dy) = (grid.dx(), grid.dy());
        let u = |i: usize, j: usize| velocity.x_at(i as isize, j as isize);
        let v = |i: usize, j: usize| velocity.y_at(i as isize, j as isize);
        // Normal fluxes live at cell centers. The two momentum equations
        // share a single transverse flux at each corner (i dx, j dy).
        let mut flux = vec![[0.0; 3]; nx * ny];
        for (i, j) in grid.iter_cells() {
            let west = (i + nx - 1) % nx;
            let south = (j + ny - 1) % ny;
            let uc = 0.5 * (u(i, j) + u(i + 1, j));
            let vc = 0.5 * (v(i, j) + v(i, j + 1));
            let uv = 0.25 * (u(i, j) + u(i, south)) * (v(i, j) + v(west, j));
            flux[j * nx + i] = [uc * uc, vc * vc, uv];
        }
        let [x0, y0] = grid.origin();
        let [fx, fy] = self.config.body_force;
        let nu = self.config.kinematic_viscosity;
        let scale = weight * dt * grid.volume() * self.config.density;
        let mut next = FaceVector2D::zero(grid);
        for (i, j) in grid.iter_cells() {
            let (west, east) = ((i + nx - 1) % nx, (i + 1) % nx);
            let (south, north) = ((j + ny - 1) % ny, (j + 1) % ny);
            let [uu, vv, uv] = flux[j * nx + i];
            let ax = (flux[j * nx + west][0] - uu) / dx + (uv - flux[north * nx + i][2]) / dy;
            let ay = (flux[south * nx + i][1] - vv) / dy + (uv - flux[j * nx + east][2]) / dx;
            let viscous = |w: &dyn Fn(usize, usize) -> f64| {
                nu * ((w(west, j) - 2.0 * w(i, j) + w(east, j)) / (dx * dx)
                    + (w(i, south) - 2.0 * w(i, j) + w(i, north)) / (dy * dy))
            };
            let (vx, vy) = (viscous(&u), viscous(&v));
            let (ii, jj) = (i as isize, j as isize);
            let update = |initial: f64, old: f64, acceleration: f64| {
                initial + blend * ((old - initial) + dt * acceleration)
            };
            next.x.set_value(
                i,
                j,
                update(self.velocity.x_at(ii, jj), u(i, j), ax + vx + fx),
            );
            next.y.set_value(
                i,
                j,
                update(self.velocity.y_at(ii, jj), v(i, j), ay + vy + fy),
            );
            let x = x0 + (i as f64 + 0.5) * dx - self.body_pivot[0];
            let y = y0 + (j as f64 + 0.5) * dy - self.body_pivot[1];
            angular.advective += scale * (x * ay - y * ax);
            angular.viscous += scale * (x * vy - y * vx);
            angular.body += scale * (x * fy - y * fx);
        }
        momentum::enforce_velocity_bounds(&mut next.x, &mut next.y, grid, self.walls());
        next.set_bounds(Bounds::periodic());
        next
    }
}
