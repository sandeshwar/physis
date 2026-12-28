//! Newtonian gravity for small planetary systems in SI units.
//!
//! Direct pair forces, a fourth-order symplectic composition for smooth
//! trajectories, and swept inelastic mergers for touching spheres. Stellar
//! luminosities are prescribed. Irradiance is unattenuated and instantaneous.
//! This model omits stellar evolution, relativistic corrections and tides.
//!
//! ```
//! use physis_sim::orbit::{DAY, System};
//! let mut solar = System::sun_earth_moon();
//! for _ in 0..24 {
//!     solar.step(DAY / 24.).unwrap();
//! }
//! assert!((solar.flux(1).unwrap() - 1361.).abs() < 2.);
//! ```

use physis_discir::KahanSum;
use std::f64::consts::PI;

/// Gravitational constant, m³/(kg s²).
pub const G: f64 = 6.67430e-11;
/// Astronomical unit, m.
pub const AU: f64 = 149_597_870_700.;
/// Mean solar day, s.
pub const DAY: f64 = 86_400.;
/// Stefan–Boltzmann constant, W/(m² K⁴).
pub const SIGMA: f64 = 5.670374419e-8;

type V = [f64; 3];

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross([x, y, z]: V, [u, v, w]: V) -> V {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}

fn finite(value: f64) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err("orbital calculation outside finite range".into())
    }
}

/// Spherical body. Mass, radius, luminosity and Bond albedo are constant
/// between impacts. A name identifies the initial body in output.
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub name: String,
    /// kg
    pub mass: f64,
    /// m
    pub radius: f64,
    /// m, in a common inertial frame
    pub position: V,
    /// m/s
    pub velocity: V,
    /// Spin angular momentum about the centre, kg m²/s.
    pub spin: V,
    /// Intrinsic radiant power in watts.
    pub luminosity: f64,
    /// Fraction of incident power reflected, 0 to 1.
    pub albedo: f64,
}

impl Body {
    /// Construct a dark, nonrotating body with zero albedo. [System::new]
    /// checks all properties after initialization.
    pub fn new(name: impl Into<String>, mass: f64, radius: f64, position: V, velocity: V) -> Self {
        Self {
            name: name.into(),
            mass,
            radius,
            position,
            velocity,
            spin: [0.; 3],
            luminosity: 0.,
            albedo: 0.,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.mass <= 0.
            || self.radius <= 0.
            || self.luminosity < 0.
            || !(0.0..=1.0).contains(&self.albedo)
            || ![self.mass, self.radius, self.luminosity]
                .into_iter()
                .chain(self.position)
                .chain(self.velocity)
                .chain(self.spin)
                .all(f64::is_finite)
        {
            return Err(format!(
                "{}: expected positive mass and radius, finite state, nonnegative luminosity and albedo in 0..=1",
                self.name
            ));
        }
        Ok(())
    }

    /// Intrinsic effective surface temperature in K from the Stefan–Boltzmann law.
    pub fn effective_temperature(&self) -> Result<f64, String> {
        self.validate()?;
        finite(
            (self.luminosity / (4. * PI * SIGMA) / self.radius / self.radius)
                .sqrt()
                .sqrt(),
        )
    }

    /// Set the intrinsic luminosity to 4πR²σT⁴, in watts.
    pub fn set_effective_temperature(&mut self, kelvin: f64) -> Result<(), String> {
        if !kelvin.is_finite() || kelvin < 0. || !self.radius.is_finite() || self.radius <= 0. {
            return Err("expected finite nonnegative temperature and positive radius".into());
        }
        self.luminosity = finite(4. * PI * SIGMA * (self.radius * kelvin * kelvin).powi(2))?;
        Ok(())
    }

    /// Newtonian acceleration at the surface in m/s², excluding rotation.
    pub fn surface_gravity(&self) -> Result<f64, String> {
        self.validate()?;
        finite(G * self.mass / self.radius / self.radius)
    }
}

/// Inertial-frame totals. Mechanical energy includes pair potential and
/// rotational kinetic energy for uniform spheres. It excludes self-binding
/// and internal energy and can change discontinuously at a merger.
#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    pub mass: f64,
    pub momentum: V,
    pub angular_momentum: V,
    pub center_of_mass: V,
    pub energy: f64,
    pub mergers: usize,
}

fn diagnostics(bodies: &[Body], mergers: usize) -> Result<Diagnostics, String> {
    let mass = finite(KahanSum::sum_of(bodies.iter().map(|b| b.mass)))?;
    let mut p = [KahanSum::new(); 3];
    let mut l = [KahanSum::new(); 3];
    let mut center = [KahanSum::new(); 3];
    let mut energy = KahanSum::new();
    for (i, a) in bodies.iter().enumerate() {
        let orbital = cross(a.position, a.velocity);
        for axis in 0..3 {
            p[axis].add(a.mass * a.velocity[axis]);
            l[axis].add(a.mass * orbital[axis]);
            l[axis].add(a.spin[axis]);
            center[axis].add(a.mass / mass * a.position[axis]);
        }
        energy.add(0.5 * a.mass * dot(a.velocity, a.velocity));
        let angular = a.spin.map(|x| x / a.radius);
        energy.add(1.25 * dot(angular, angular) / a.mass);
        for b in &bodies[..i] {
            let distance = finite(norm(sub(a.position, b.position)))?;
            energy.add(-G * a.mass / distance * b.mass);
        }
    }
    let momentum = p.map(|x| x.value());
    let angular_momentum = l.map(|x| x.value());
    let center_of_mass = center.map(|x| x.value());
    for value in momentum
        .into_iter()
        .chain(angular_momentum)
        .chain(center_of_mass)
    {
        finite(value)?;
    }
    Ok(Diagnostics {
        mass,
        momentum,
        angular_momentum,
        center_of_mass,
        energy: finite(energy.value())?,
        mergers,
    })
}

/// Identical physical state on failure. Scratch storage is reused across steps.
pub struct System {
    bodies: Vec<Body>,
    trial: Vec<Body>,
    time: f64,
    clock_error: f64,
    totals: Diagnostics,
}

impl System {
    /// Validate initial data. Initially touching or overlapping bodies merge
    /// in input order before any force evaluation.
    pub fn new(mut bodies: Vec<Body>) -> Result<Self, String> {
        if bodies.is_empty() {
            return Err("orbital system needs at least one body".into());
        }
        for b in &bodies {
            b.validate()?;
        }
        let initial = bodies.len();
        drift_with_mergers(&mut bodies, 0.)?;
        let totals = diagnostics(&bodies, initial - bodies.len())?;
        Ok(Self {
            bodies,
            trial: Vec::new(),
            time: 0.,
            clock_error: 0.,
            totals,
        })
    }

    /// Approximate circular Jacobi initial conditions in the system's
    /// centre-of-mass frame. Ordering is Sun, Earth, Moon. No epoch implied.
    pub fn sun_earth_moon() -> Self {
        let sun = 1.3271244e20 / G;
        let earth = 3.986004e14 / G;
        let moon = 4.9028e12 / G;
        let pair = earth + moon;
        let total = sun + pair;
        let d = 384_400_000.;
        let v = (G * total / AU).sqrt();
        let w = (G * pair / d).sqrt();
        let (sin, cos) = 5.145_f64.to_radians().sin_cos();
        let mut star = Body::new(
            "Sun",
            sun,
            6.957e8,
            [-AU * pair / total, 0., 0.],
            [0., -v * pair / total, 0.],
        );
        star.luminosity = 3.828e26;
        let satellite = |name, mass, radius, fraction: f64, albedo| {
            let mut b = Body::new(
                name,
                mass,
                radius,
                [AU * sun / total + fraction * d, 0., 0.],
                [0., v * sun / total + fraction * w * cos, fraction * w * sin],
            );
            b.albedo = albedo;
            b
        };
        Self::new(vec![
            star,
            satellite("Earth", earth, 6_371_000., -moon / pair, 0.30),
            satellite("Moon", moon, 1_737_400., earth / pair, 0.12),
        ])
        .expect("valid barycentric solar system")
    }

    pub fn bodies(&self) -> &[Body] {
        &self.bodies
    }

    /// Elapsed seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn diagnostics(&self) -> Diagnostics {
        self.totals
    }

    /// Sum of direct, unshadowed flux from other bodies in W/m² on a
    /// surface locally perpendicular to each incoming beam.
    pub fn flux(&self, index: usize) -> Result<f64, String> {
        let target = self.bodies.get(index).ok_or("unknown orbital body")?;
        let mut flux = KahanSum::new();
        for (i, source) in self.bodies.iter().enumerate() {
            if i != index && source.luminosity > 0. {
                let r = sub(source.position, target.position);
                flux.add(source.luminosity / (4. * PI) / dot(r, r));
            }
        }
        finite(flux.value())
    }

    /// Temperature in K for a uniformly reradiating sphere with unit thermal
    /// emissivity, no atmosphere, no heat storage and no internal heating.
    pub fn equilibrium_temperature(&self, index: usize) -> Result<f64, String> {
        let flux = self.flux(index)?;
        finite(
            (flux * (1. - self.bodies[index].albedo) / (4. * SIGMA))
                .sqrt()
                .sqrt(),
        )
    }

    /// Advance by positive seconds, subdividing for close and fast pairs.
    /// For long smooth orbits use a constant step well below the dynamical
    /// timescale and verify convergence under step halving.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let corrected = dt - self.clock_error;
        let next = self.time + corrected;
        if !next.is_finite() || next <= self.time || dt <= 0. {
            return Err("expected a positive finite orbital step that advances time".into());
        }
        // Only a merger changes names and material properties. A failed
        // merge also shortens the scratch vector, forcing a full refresh.
        if self.trial.len() == self.bodies.len() {
            for (trial, body) in self.trial.iter_mut().zip(&self.bodies) {
                trial.position = body.position;
                trial.velocity = body.velocity;
            }
        } else {
            self.trial.clone_from(&self.bodies);
        }
        let mut left = dt;
        for _ in 0..100_000 {
            let (h, close) = limit(&self.trial, left)?;
            if h <= 0. || left - h == left {
                return Err("orbital substep underflow, reduce dt".into());
            }
            if self.trial.len() == 1 {
                drift(&mut self.trial, h);
            } else if close {
                kick(&mut self.trial, 0.5 * h);
                drift_with_mergers(&mut self.trial, h)?;
                kick(&mut self.trial, 0.5 * h);
            } else {
                fourth_order(&mut self.trial, h)?;
            }
            left -= h;
            if left == 0. {
                let count = self.totals.mergers + self.bodies.len() - self.trial.len();
                let totals = diagnostics(&self.trial, count)?;
                std::mem::swap(&mut self.trial, &mut self.bodies);
                self.totals = totals;
                self.clock_error = (next - self.time) - corrected;
                self.time = next;
                return Ok(());
            }
        }
        Err("orbital step exceeds 100000 substeps, reduce dt".into())
    }
}

// Resolve the shorter of pair crossing time and inverse Kepler frequency.
// A large separation between radii avoids negative composition stages
// around an irreversible merger.
fn limit(bodies: &[Body], dt: f64) -> Result<(f64, bool), String> {
    let mut h = dt;
    let mut close = false;
    for (i, a) in bodies.iter().enumerate() {
        for b in &bodies[..i] {
            let d = finite(norm(sub(a.position, b.position)))?;
            let speed = finite(norm(sub(a.velocity, b.velocity)))?;
            let near = d <= 2. * (a.radius + b.radius);
            close |= near;
            let fraction = if near { 0.01 } else { 0.1 };
            h = h.min(fraction * d / speed.max((G * (a.mass + b.mass) / d).sqrt()));
        }
    }
    Ok((h, close))
}

// Equal and opposite pair impulses. No artificial force softening.
fn kick(bodies: &mut [Body], h: f64) {
    for i in 1..bodies.len() {
        let (left, right) = bodies.split_at_mut(i);
        let a = &mut right[0];
        for b in left {
            let r = sub(b.position, a.position);
            let d = norm(r);
            let scale = G * h / d / d / d;
            for (axis, x) in r.into_iter().enumerate() {
                let delta = scale * x;
                a.velocity[axis] += delta * b.mass;
                b.velocity[axis] -= delta * a.mass;
            }
        }
    }
}

fn drift(bodies: &mut [Body], h: f64) {
    for a in bodies {
        for (x, v) in a.position.iter_mut().zip(a.velocity) {
            *x += h * v;
        }
    }
}

// Yoshida triple jump with adjacent kicks combined. The negative middle
// stage cannot be used to apply an impact. Reject unsafe stage crossings
// under unusually large tidal accelerations from a third body.
fn fourth_order(bodies: &mut [Body], h: f64) -> Result<(), String> {
    const W: f64 = 1.3512071919596578;
    kick(bodies, 0.5 * W * h);
    for (factor, next) in [(W, 1. - W), (1. - 2. * W, 1. - W), (W, W)] {
        let duration = factor * h;
        for (i, a) in bodies.iter().enumerate() {
            for b in &bodies[..i] {
                let d = norm(sub(a.position, b.position));
                let travel = duration.abs() * norm(sub(a.velocity, b.velocity));
                if d - travel <= a.radius + b.radius {
                    return Err("unsafe orbital drift near an impact, reduce dt".into());
                }
            }
        }
        drift(bodies, duration);
        kick(bodies, 0.5 * next * h);
    }
    Ok(())
}

// Entry time along a linear drift. Use the perpendicular impact distance
// and the conjugate root to avoid cancellation near contact.
fn hit(a: &Body, b: &Body, h: f64) -> Result<Option<f64>, String> {
    let r = sub(b.position, a.position);
    let d = finite(norm(r))?;
    let radius = finite(a.radius + b.radius)?;
    if d <= radius {
        return Ok(Some(0.));
    }
    if h == 0. {
        return Ok(None);
    }
    let v = sub(b.velocity, a.velocity);
    let speed = finite(norm(v))?;
    if speed == 0. || speed * h < d - radius {
        return Ok(None);
    }
    let axis = v.map(|x| x / speed);
    let along = -dot(r, axis);
    if along <= 0. {
        return Ok(None);
    }
    let impact = norm(cross(r, axis));
    if impact > radius {
        return Ok(None);
    }
    let chord = ((radius - impact) * (radius + impact)).sqrt();
    let t = (d - radius) * ((d + radius) / (along + chord)) / speed;
    Ok((t <= h).then_some(t))
}

fn drift_with_mergers(bodies: &mut Vec<Body>, mut left: f64) -> Result<(), String> {
    loop {
        let mut first = None;
        let mut h = left;
        for (i, a) in bodies.iter().enumerate() {
            for (j, b) in bodies[..i].iter().enumerate() {
                if let Some(t) = hit(a, b, h)?
                    && (first.is_none() || t < h)
                {
                    first = Some((j, i));
                    h = t;
                }
            }
        }
        drift(bodies, h);
        let Some((j, i)) = first else {
            return Ok(());
        };
        let b = bodies.remove(i);
        let a = &mut bodies[j];
        let mass = finite(a.mass + b.mass)?;
        let (f, g) = (a.mass / mass, b.mass / mass);
        let orbital = cross(sub(b.position, a.position), sub(b.velocity, a.velocity));
        let reduced = f * b.mass;
        for (k, l) in orbital.into_iter().enumerate() {
            a.spin[k] += b.spin[k] + reduced * l;
            a.position[k] = f * a.position[k] + g * b.position[k];
            a.velocity[k] = f * a.velocity[k] + g * b.velocity[k];
        }
        a.mass = mass;
        a.radius = a.radius.max(b.radius)
            * (1. + (a.radius.min(b.radius) / a.radius.max(b.radius)).powi(3)).cbrt();
        a.luminosity += b.luminosity;
        a.albedo = (f * a.albedo + g * b.albedo).clamp(0., 1.);
        a.name.push('+');
        a.name.push_str(&b.name);
        a.validate()?;
        left -= h;
    }
}
