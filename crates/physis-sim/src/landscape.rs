//! Local east/north/up models in SI units. See docs/environment.md.
use crate::geometry::{Mesh, cross, dot, norm, sub, unit};
use std::array::from_fn;

type Point = [f64; 3];

/// Regular terrain samples. Heights refer to sea level. The two triangular
/// facets of each pixel are shared by elevation queries and collision tests.
#[derive(Clone, Debug)]
pub struct Terrain {
    pub(crate) mesh: Mesh,
    dims: [usize; 2],
    spacing: [f64; 2],
}
impl Terrain {
    /// Row-major samples from the south-west corner, east varying fastest.
    pub fn new([nx, ny]: [usize; 2], spacing: [f64; 2], heights: Vec<f64>) -> Result<Self, String> {
        if nx < 2
            || ny < 2
            || nx.checked_mul(ny) != Some(heights.len())
            || heights.len() > 2_000_000
            || !spacing.iter().all(|s| s.is_finite() && *s > 0.)
        {
            return Err("expected 2–2000000 terrain samples with finite positive spacing and both dimensions >= 2".into());
        }
        let points = heights
            .into_iter()
            .enumerate()
            .map(|(i, h)| {
                [
                    (i % nx) as f64 * spacing[0],
                    (i / nx) as f64 * spacing[1],
                    h,
                ]
            })
            .collect();
        let mut faces = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let i = y * nx + x;
                faces.extend([[i, i + 1, i + nx + 1], [i, i + nx + 1, i + nx]]);
            }
        }
        Ok(Self {
            mesh: Mesh::new(points, faces)?,
            dims: [nx, ny],
            spacing,
        })
    }
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
    pub fn elevation(&self, x: f64, y: f64) -> Option<f64> {
        let [nx, ny] = self.dims;
        let [x, y] = [x / self.spacing[0], y / self.spacing[1]];
        if !(0.0..=(nx - 1) as f64).contains(&x) || !(0.0..=(ny - 1) as f64).contains(&y) {
            return None;
        }
        let (i, j) = ((x as usize).min(nx - 2), (y as usize).min(ny - 2));
        let (u, v) = (x - i as f64, y - j as f64);
        let n = i + nx * j;
        let h = |offset: usize| self.mesh.vertices()[n + offset][2];
        Some(if u >= v {
            (1. - u) * h(0) + (u - v) * h(1) + v * h(nx + 1)
        } else {
            (1. - v) * h(0) + (v - u) * h(nx) + u * h(nx + 1)
        })
    }
}

/// Single bending mode of a circular trunk with a concentrated crown mass.
/// Lateral tip displacement and velocity are relative to the moving ground.
#[derive(Clone, Copy, Debug)]
pub struct Tree {
    height: f64,
    radius: f64,
    mass: f64,
    drag_area: f64,
    stiffness: f64,
    damping: f64,
    displacement: f64,
    velocity: f64,
}
impl Tree {
    /// Drag area includes the canopy's effective drag coefficient.
    pub fn new(
        height: f64,
        radius: f64,
        young: f64,
        mass: f64,
        drag_area: f64,
        damping_ratio: f64,
        gravity: f64,
    ) -> Result<Self, String> {
        let inertia = std::f64::consts::FRAC_PI_4 * radius.powi(4);
        let stiffness = 3. * young * inertia / height.powi(3);
        let damping = 2. * damping_ratio * (mass * stiffness).sqrt();
        if ![height, radius, young, mass, stiffness, gravity]
            .iter()
            .all(|&x| x > 0. && x.is_finite())
            || ![drag_area, damping_ratio, damping]
                .iter()
                .all(|&x| x >= 0. && x.is_finite())
            || mass * gravity
                >= std::f64::consts::PI.powi(2) * young * inertia / (4. * height.powi(2))
        {
            return Err("invalid tree parameters or crown load beyond Euler stability".into());
        }
        Ok(Self {
            height,
            radius,
            mass,
            drag_area,
            stiffness,
            damping,
            displacement: 0.,
            velocity: 0.,
        })
    }
    pub fn displacement(&self) -> f64 {
        self.displacement
    }
    pub fn velocity(&self) -> f64 {
        self.velocity
    }
    pub fn frequency_hz(&self) -> f64 {
        (self.stiffness / self.mass).sqrt() / std::f64::consts::TAU
    }
    /// Elastic fibre stress from base bending moment in Pa.
    pub fn bending_stress(&self) -> f64 {
        4. * self.stiffness * self.displacement.abs() * self.height
            / (std::f64::consts::PI * self.radius.powi(3))
    }
    /// Wind and ground motion along the east axis. Implicit midpoint balances
    /// the nonlinear crown drag against elasticity, inertia and damping.
    pub fn step(
        &mut self,
        dt: f64,
        wind: f64,
        density: f64,
        ground_acceleration: f64,
    ) -> Result<(), String> {
        if !wind.is_finite()
            || !ground_acceleration.is_finite()
            || !density.is_finite()
            || density < 0.
            || !dt.is_finite()
            || dt <= 0.
            || dt * self.frequency_hz() > 0.1
        {
            return Err("tree needs finite forcing and at least ten steps per period".into());
        }
        let a = 2. * self.mass / dt + self.damping + 0.5 * dt * self.stiffness;
        let b = 2. * self.mass / dt * self.velocity
            - self.stiffness * self.displacement
            - self.mass * ground_acceleration;
        let r = a * wind - b;
        // Solve a*u + D*|u|*u = r for relative wind at the midpoint.
        let relative = 2. * r / (a + (a * a + 2. * density * self.drag_area * r.abs()).sqrt());
        let mid = wind - relative;
        let x = self.displacement + dt * mid;
        let v = 2. * mid - self.velocity;
        if !x.is_finite() || !v.is_finite() || x.abs() > 0.1 * self.height {
            return Err("tree deflection exceeds the linear bending regime".into());
        }
        self.displacement = x;
        self.velocity = v;
        Ok(())
    }
}

/// Point-mass, coordinated-flight model with a parabolic drag polar.
/// The flight path is resolved in 3D, with prescribed bank and lift.
#[derive(Clone, Copy, Debug)]
pub struct Aircraft {
    pub position: Point,
    pub velocity: Point,
    pub mass: f64,
    pub wing_area: f64,
    pub zero_lift_drag: f64,
    pub induced_drag: f64,
    pub max_lift: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Controls {
    /// Thrust along the relative air velocity, N.
    pub thrust: f64,
    pub lift_coefficient: f64,
    /// Right bank in radians.
    pub bank: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Airflow {
    pub wind: Point,
    pub density: f64,
    pub gravity: f64,
}

impl Aircraft {
    pub fn acceleration(&self, air: Airflow, c: Controls) -> Result<Point, String> {
        if ![
            self.mass,
            self.wing_area,
            self.max_lift,
            air.density,
            air.gravity,
        ]
        .iter()
        .all(|&x| x.is_finite() && x > 0.)
            || ![self.zero_lift_drag, self.induced_drag, c.thrust]
                .iter()
                .all(|&x| x.is_finite() && x >= 0.)
            || !c.lift_coefficient.is_finite()
            || c.lift_coefficient.abs() > self.max_lift
            || !c.bank.is_finite()
        {
            return Err("invalid flight parameters or lift beyond the stall limit".into());
        }
        let rel = sub(self.velocity, air.wind);
        let heading = unit(rel).ok_or("no relative airspeed")?;
        let right = unit(cross(heading, [0., 0., 1.]))
            .ok_or("vertical flight is outside coordinated flight model")?;
        let up = cross(right, heading);
        let (s, b) = c.bank.sin_cos();
        let q = 0.5 * air.density * dot(rel, rel) * self.wing_area;
        let drag = q * (self.zero_lift_drag + self.induced_drag * c.lift_coefficient.powi(2));
        let lift = q * c.lift_coefficient;
        let mut a = from_fn(|i| {
            ((c.thrust - drag) * heading[i] + lift * (b * up[i] + s * right[i])) / self.mass
        });
        a[2] -= air.gravity;
        if !a.iter().all(|x| x.is_finite()) {
            return Err("non-finite flight acceleration".into());
        }
        Ok(a)
    }

    /// RK4 with stage velocities, holding controls and ambient air fixed for
    /// one short interval. An intercepted terrain facet ends flight at impact.
    /// Returns elapsed time and whether the surface was hit.
    pub fn step(
        &mut self,
        dt: f64,
        air: Airflow,
        c: Controls,
        terrain: &Terrain,
    ) -> Result<(f64, bool), String> {
        if !(0. < dt && dt <= 0.1 && self.position.iter().all(|v| v.is_finite())) {
            return Err("flight needs finite position and step in (0,0.1] seconds".into());
        }
        if terrain
            .elevation(self.position[0], self.position[1])
            .is_none_or(|z| z >= self.position[2])
        {
            return Err("aircraft must start above the terrain".into());
        }
        let add = |v: Point, a: Point, t: f64| from_fn(|i| v[i] + t * a[i]);
        let v = self.velocity;
        let a = self.acceleration(air, c)?;
        let v2 = add(v, a, dt * 0.5);
        let b = Self {
            velocity: v2,
            ..*self
        }
        .acceleration(air, c)?;
        let v3 = add(v, b, dt * 0.5);
        let d = Self {
            velocity: v3,
            ..*self
        }
        .acceleration(air, c)?;
        let v4 = add(v, d, dt);
        let e = Self {
            velocity: v4,
            ..*self
        }
        .acceleration(air, c)?;
        let average = |a: Point, b: Point, c: Point, d: Point| {
            from_fn(|i| (a[i] + 2. * b[i] + 2. * c[i] + d[i]) / 6.)
        };
        let delta = average(v, v2, v3, v4);
        let mut t = dt;
        let mut impact = false;
        if let Some(hit) = terrain.mesh.ray_hit(self.position, delta)
            && hit.distance <= dt * norm(delta)
        {
            t = hit.distance / norm(delta);
            impact = true;
        }
        let x = add(self.position, delta, t);
        let v = add(v, average(a, b, d, e), t);
        if terrain.elevation(x[0], x[1]).is_none() || !x.into_iter().chain(v).all(f64::is_finite) {
            return Err("aircraft left the terrain domain or produced non-finite state".into());
        }
        self.position = x;
        self.velocity = v;
        Ok((t, impact))
    }
}
