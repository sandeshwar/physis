//! Small astrophysics toolkit: a softened Newtonian N-body integrator
//! (kick-drift-kick leapfrog), the Lane-Emden equation for polytropes
//! integrated with RK4 from the series solution at the centre, and
//! Schwarzschild perihelion precession from the u(phi) orbit equation.
//! Standard library only; caller-chosen units throughout (G is explicit).

use std::error::Error;
use std::f64::consts::PI;
use std::fmt;

/// Errors from the astro module.
#[derive(Clone, Debug, PartialEq)]
pub enum AstroError {
    InvalidInput(String),
    IntegrationFailed(String),
}

impl fmt::Display for AstroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "{msg}"),
            Self::IntegrationFailed(msg) => write!(f, "{msg}"),
        }
    }
}

impl Error for AstroError {}

pub type AstroResult<T> = Result<T, AstroError>;

type Vec3 = [f64; 3];

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn check_body(body: &Body) -> AstroResult<()> {
    if !body.mass.is_finite() || body.mass <= 0.0 {
        return Err(AstroError::InvalidInput(
            "body mass must be positive and finite".to_string(),
        ));
    }
    if body
        .position
        .iter()
        .chain(body.velocity.iter())
        .any(|v| !v.is_finite())
    {
        return Err(AstroError::InvalidInput(
            "body position and velocity must be finite".to_string(),
        ));
    }
    Ok(())
}

/// One gravitating body: position and velocity in a common inertial
/// frame, plus a positive mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub position: Vec3,
    pub velocity: Vec3,
    pub mass: f64,
}

impl Body {
    pub fn new(position: Vec3, velocity: Vec3, mass: f64) -> AstroResult<Self> {
        let body = Self {
            position,
            velocity,
            mass,
        };
        check_body(&body)?;
        Ok(body)
    }
}

/// Direct-summation N-body system with Plummer softening eps: pairs
/// interact through sqrt(|r_i - r_j|^2 + eps^2) in place of the distance.
#[derive(Clone, Debug, PartialEq)]
pub struct NBody {
    pub bodies: Vec<Body>,
    pub g: f64,
    pub softening: f64,
}

impl NBody {
    pub fn new(bodies: Vec<Body>, g: f64, softening: f64) -> AstroResult<Self> {
        if bodies.is_empty() {
            return Err(AstroError::InvalidInput(
                "NBody needs at least one body".to_string(),
            ));
        }
        if !g.is_finite() || g < 0.0 {
            return Err(AstroError::InvalidInput(
                "gravitational constant must be finite and non-negative".to_string(),
            ));
        }
        if !softening.is_finite() || softening < 0.0 {
            return Err(AstroError::InvalidInput(
                "softening must be finite and non-negative".to_string(),
            ));
        }
        for body in &bodies {
            check_body(body)?;
        }
        Ok(Self {
            bodies,
            g,
            softening,
        })
    }

    /// Equal-mass circular binary with G = 1 and no softening: each body
    /// sits at distance separation/2 from the centre of mass and moves
    /// tangentially at half the relative circular speed.
    pub fn circular_binary(mass: f64, separation: f64) -> AstroResult<Self> {
        if !mass.is_finite() || mass <= 0.0 || !separation.is_finite() || separation <= 0.0 {
            return Err(AstroError::InvalidInput(
                "mass and separation must be positive and finite".to_string(),
            ));
        }
        let each_speed = 0.5 * (2.0 * mass / separation).sqrt();
        let half = 0.5 * separation;
        let first = Body::new([-half, 0.0, 0.0], [0.0, -each_speed, 0.0], mass)?;
        let second = Body::new([half, 0.0, 0.0], [0.0, each_speed, 0.0], mass)?;
        Self::new(vec![first, second], 1.0, 0.0)
    }

    /// Pairwise gravitational accelerations at the current positions.
    pub fn accelerations(&self) -> AstroResult<Vec<Vec3>> {
        let eps2 = self.softening * self.softening;
        let count = self.bodies.len();
        let mut acc = vec![[0.0, 0.0, 0.0]; count];
        for i in 0..count {
            for j in (i + 1)..count {
                let delta = sub(self.bodies[i].position, self.bodies[j].position);
                let r2 = dot(delta, delta) + eps2;
                if r2 <= 0.0 || !r2.is_finite() {
                    return Err(AstroError::IntegrationFailed(
                        "coincident bodies with zero softening".to_string(),
                    ));
                }
                let factor = self.g / (r2 * r2.sqrt());
                acc[i] = add(acc[i], scale(delta, -factor * self.bodies[j].mass));
                acc[j] = add(acc[j], scale(delta, factor * self.bodies[i].mass));
            }
        }
        Ok(acc)
    }

    /// One kick-drift-kick leapfrog step of size dt. Velocities are
    /// synchronized with positions at the end of the step.
    pub fn leapfrog_step(&mut self, dt: f64) -> AstroResult<()> {
        if !dt.is_finite() {
            return Err(AstroError::InvalidInput("dt must be finite".to_string()));
        }
        if dt == 0.0 {
            return Ok(());
        }
        let mut acc = self.accelerations()?;
        for (body, a) in self.bodies.iter_mut().zip(acc.iter()) {
            body.velocity = add(body.velocity, scale(*a, 0.5 * dt));
        }
        for body in &mut self.bodies {
            body.position = add(body.position, scale(body.velocity, dt));
        }
        acc = self.accelerations()?;
        for (body, a) in self.bodies.iter_mut().zip(acc.iter()) {
            body.velocity = add(body.velocity, scale(*a, 0.5 * dt));
        }
        Ok(())
    }

    /// Advance by one leapfrog step; alias for leapfrog_step.
    pub fn step(&mut self, dt: f64) -> AstroResult<()> {
        self.leapfrog_step(dt)
    }

    /// Total kinetic plus softened potential energy:
    /// sum_i 0.5 m_i |v_i|^2 - sum_{i<j} G m_i m_j / sqrt(d_ij^2 + eps^2).
    pub fn total_energy(&self) -> f64 {
        let eps2 = self.softening * self.softening;
        let kinetic: f64 = self
            .bodies
            .iter()
            .map(|b| 0.5 * b.mass * dot(b.velocity, b.velocity))
            .sum();
        let mut potential = 0.0;
        for i in 0..self.bodies.len() {
            for j in (i + 1)..self.bodies.len() {
                let delta = sub(self.bodies[i].position, self.bodies[j].position);
                let distance = (dot(delta, delta) + eps2).sqrt();
                potential -= self.g * self.bodies[i].mass * self.bodies[j].mass / distance;
            }
        }
        kinetic + potential
    }

    /// Total angular momentum about the origin, sum_i m_i r_i x v_i.
    pub fn total_angular_momentum(&self) -> Vec3 {
        let mut total = [0.0, 0.0, 0.0];
        for body in &self.bodies {
            total = add(total, scale(cross(body.position, body.velocity), body.mass));
        }
        total
    }

    /// Total linear momentum, sum_i m_i v_i.
    pub fn total_momentum(&self) -> Vec3 {
        let mut total = [0.0, 0.0, 0.0];
        for body in &self.bodies {
            total = add(total, scale(body.velocity, body.mass));
        }
        total
    }

    /// Centre of mass, sum_i m_i r_i / sum_i m_i. A zero total mass
    /// (only reachable by mutating the public fields) returns the origin.
    pub fn center_of_mass(&self) -> Vec3 {
        let total_mass: f64 = self.bodies.iter().map(|b| b.mass).sum();
        if total_mass == 0.0 || !total_mass.is_finite() {
            return [0.0, 0.0, 0.0];
        }
        let mut weighted = [0.0, 0.0, 0.0];
        for body in &self.bodies {
            weighted = add(weighted, scale(body.position, body.mass));
        }
        scale(weighted, 1.0 / total_mass)
    }
}

fn rk4<F>(x: f64, y: [f64; 2], h: f64, deriv: &F) -> [f64; 2]
where
    F: Fn(f64, [f64; 2]) -> [f64; 2],
{
    let k1 = deriv(x, y);
    let y2 = [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]];
    let k2 = deriv(x + 0.5 * h, y2);
    let y3 = [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]];
    let k3 = deriv(x + 0.5 * h, y3);
    let y4 = [y[0] + h * k3[0], y[1] + h * k3[1]];
    let k4 = deriv(x + h, y4);
    [
        y[0] + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
        y[1] + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
    ]
}

/// Sampled Lane-Emden solution up to and including the first zero.
#[derive(Clone, Debug, PartialEq)]
pub struct LaneEmdenSolution {
    pub xi: Vec<f64>,
    pub theta: Vec<f64>,
    pub first_zero: f64,
}

/// Integrate theta'' + (2/xi) theta + theta^n = 0 with theta(0) = 1 and
/// theta(0) derivative 0, using classical RK4 with the given step. The
/// singular point is avoided by starting at xi = 1e-3 from the series
/// theta = 1 - xi^2/6 + n xi^4/120 and theta derivative -xi/3 + n xi^3/30.
/// Integration stops at the first zero of theta, located by linear
/// interpolation inside the crossing step. The polytropic index must
/// satisfy 0 <= n < 5 (n = 5 has no finite zero).
pub fn lane_emden_profile(n: f64, step: f64) -> AstroResult<LaneEmdenSolution> {
    if !n.is_finite() || !(0.0..5.0).contains(&n) {
        return Err(AstroError::InvalidInput(
            "polytropic index must satisfy 0 <= n < 5".to_string(),
        ));
    }
    if !step.is_finite() || step <= 0.0 {
        return Err(AstroError::InvalidInput(
            "step must be positive and finite".to_string(),
        ));
    }
    let deriv = |xi: f64, y: [f64; 2]| {
        let theta = if y[0] > 0.0 { y[0] } else { 0.0 };
        [y[1], -theta.powf(n) - 2.0 * y[1] / xi]
    };
    let xi0: f64 = 1e-3;
    let mut xi = xi0;
    let mut y = [
        1.0 - xi0 * xi0 / 6.0 + n * xi0.powi(4) / 120.0,
        -xi0 / 3.0 + n * xi0.powi(3) / 30.0,
    ];
    let mut xs = vec![xi];
    let mut thetas = vec![y[0]];
    let max_steps = 5_000_000usize;
    for _ in 0..max_steps {
        let next = rk4(xi, y, step, &deriv);
        if !next[0].is_finite() || !next[1].is_finite() {
            return Err(AstroError::IntegrationFailed(
                "Lane-Emden integration produced a non-finite value".to_string(),
            ));
        }
        if next[0] <= 0.0 {
            let frac = y[0] / (y[0] - next[0]);
            let zero = xi + frac * step;
            if zero > xi {
                xs.push(zero);
                thetas.push(0.0);
            }
            return Ok(LaneEmdenSolution {
                xi: xs,
                theta: thetas,
                first_zero: zero,
            });
        }
        xi += step;
        y = next;
        xs.push(xi);
        thetas.push(y[0]);
    }
    Err(AstroError::IntegrationFailed(
        "Lane-Emden first zero not reached".to_string(),
    ))
}

/// Lane-Emden profile with the default step 1e-3.
pub fn lane_emden(n: f64) -> AstroResult<LaneEmdenSolution> {
    lane_emden_profile(n, 1e-3)
}

/// First zero of the Lane-Emden function for index n (default step).
pub fn lane_emden_first_zero(n: f64) -> AstroResult<f64> {
    Ok(lane_emden(n)?.first_zero)
}

/// Schwarzschild perihelion precession per orbit, in radians, measured
/// as the mean excess of successive perihelion azimuths over 2 pi.
/// The orbit equation for u = 1/r,
/// u'' + u = mu/h^2 + 3 mu u^2/c^2 with h^2 = mu a (1-e^2),
/// is integrated in azimuth phi with RK4 starting
/// at perihelion (u = 1/(a(1-e)), du/dphi = 0); successive maxima of u
/// are the perihelia. The eccentricity must satisfy 0 < e < 1: a
/// circular orbit has no perihelion to track and e >= 1 is unbound.
pub fn schwarzschild_precession(mu: f64, c: f64, a: f64, e: f64) -> AstroResult<f64> {
    schwarzschild_precession_with_step(mu, c, a, e, 1e-3)
}

/// Schwarzschild precession with a caller-chosen azimuth step dphi;
/// smaller steps give more accurate perihelion locations.
pub fn schwarzschild_precession_with_step(
    mu: f64,
    c: f64,
    a: f64,
    e: f64,
    dphi: f64,
) -> AstroResult<f64> {
    if [mu, c, a].iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(AstroError::InvalidInput(
            "mu, c and a must be positive and finite".to_string(),
        ));
    }
    if !e.is_finite() || e <= 0.0 || e >= 1.0 {
        return Err(AstroError::InvalidInput(
            "eccentricity must satisfy 0 < e < 1".to_string(),
        ));
    }
    if !dphi.is_finite() || dphi <= 0.0 {
        return Err(AstroError::InvalidInput(
            "dphi must be positive and finite".to_string(),
        ));
    }
    let h2 = mu * a * (1.0 - e * e);
    let deriv = |_phi: f64, y: [f64; 2]| [y[1], mu / h2 + 3.0 * mu * y[0] * y[0] / (c * c) - y[0]];
    let perihelion_r = a * (1.0 - e);
    let mut y = [1.0 / perihelion_r, 0.0];
    let mut phi = 0.0;
    let mut peaks = vec![0.0];
    let max_phi = 24.0 * PI;
    while peaks.len() < 3 && phi < max_phi {
        let next = rk4(phi, y, dphi, &deriv);
        if !next[0].is_finite() || !next[1].is_finite() || next[0] <= 0.0 {
            return Err(AstroError::IntegrationFailed(
                "Schwarzschild integration left the bound orbit".to_string(),
            ));
        }
        if y[1] > 0.0 && next[1] <= 0.0 {
            let frac = y[1] / (y[1] - next[1]);
            peaks.push(phi + frac * dphi);
        }
        y = next;
        phi += dphi;
    }
    if peaks.len() < 3 {
        return Err(AstroError::IntegrationFailed(
            "could not detect two successive perihelia".to_string(),
        ));
    }
    let first_interval = (peaks[1] - peaks[0]) - 2.0 * PI;
    let second_interval = (peaks[2] - peaks[1]) - 2.0 * PI;
    Ok(0.5 * (first_interval + second_interval))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn separation(system: &NBody) -> f64 {
        let delta = sub(system.bodies[0].position, system.bodies[1].position);
        dot(delta, delta).sqrt()
    }

    #[test]
    fn circular_binary_survives_2000_leapfrog_steps() {
        let mut system = NBody::circular_binary(1.0, 1.0).unwrap();
        let energy0 = system.total_energy();
        let angular0 = system.total_angular_momentum();
        let sep0 = separation(&system);
        for _ in 0..2000 {
            system.step(0.002).unwrap();
        }
        let sep1 = separation(&system);
        let energy1 = system.total_energy();
        let angular1 = system.total_angular_momentum();
        let drift = ((energy1 - energy0) / energy0).abs();
        let ang_err = sub(angular1, angular0);
        let ang_norm_err = dot(ang_err, ang_err).sqrt();
        let com = system.center_of_mass();
        println!(
            "binary sep0 {sep0:.12} sep1 {sep1:.12} energy0 {energy0:.12} energy1 {energy1:.12} rel_drift {drift:e} ang_err {ang_norm_err:e} com {:?}",
            com
        );
        assert!(((sep1 - sep0) / sep0).abs() < 0.03);
        assert!(drift < 1e-3);
        assert!(ang_norm_err < 1e-9);
        assert!(dot(com, com).sqrt() < 1e-9);
    }

    #[test]
    fn softening_keeps_coincident_energy_finite() {
        let first = Body::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0).unwrap();
        let system = NBody::new(vec![first, first], 1.0, 0.1).unwrap();
        let energy = system.total_energy();
        println!("softened coincident energy {energy:.12} expected -10");
        assert!(energy.is_finite());
        assert!((energy + 10.0).abs() < 1e-12);
        let com = system.center_of_mass();
        assert_eq!(com, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn lane_emden_n1_matches_sinc_profile() {
        let solution = lane_emden_profile(1.0, 0.001).unwrap();
        let zero = solution.first_zero;
        println!(
            "lane-emden n=1 first zero {zero:.12} pi {:.12} samples {}",
            PI,
            solution.xi.len()
        );
        // RK4 at step 1e-3 reaches ~2.4e-8 relative on this fixture; the
        // asserted bound leaves ~40x headroom for platform rounding only.
        assert!(((zero - PI) / PI).abs() < 1e-6);
        assert_eq!(*solution.xi.last().unwrap(), zero);
        assert_eq!(*solution.theta.last().unwrap(), 0.0);
        for &target in &[1.0f64, 2.0, 3.0] {
            let mut best = 0usize;
            let mut best_err = f64::INFINITY;
            for (idx, &xi) in solution.xi.iter().enumerate() {
                let err = (xi - target).abs();
                if err < best_err {
                    best_err = err;
                    best = idx;
                }
            }
            let xi = solution.xi[best];
            let exact = xi.sin() / xi;
            let rel = ((solution.theta[best] - exact) / exact).abs();
            println!(
                "lane-emden n=1 at xi {xi:.6} theta {:.12} exact sin/xi {exact:.12} rel {rel:e}",
                solution.theta[best]
            );
            // The tested profile points agree with the analytic sinc form to
            // <=1.4e-12 relative; assert <1e-9.
            assert!(rel < 1e-9);
        }
    }

    #[test]
    fn lane_emden_n3_first_zero() {
        let zero = lane_emden_first_zero(3.0).unwrap();
        let expected = 6.89684862;
        println!("lane-emden n=3 first zero {zero:.10} expected {expected}");
        // Measured relative error is ~2.6e-9; assert <1e-6.
        assert!(((zero - expected) / expected).abs() < 1e-6);
    }

    #[test]
    fn schwarzschild_precession_matches_first_order_formula() {
        let (mu, c, a, e) = (1.0, 10.0, 20.0, 0.3);
        let measured = schwarzschild_precession(mu, c, a, e).unwrap();
        let expected = 6.0 * PI * mu / (c * c * a * (1.0 - e * e));
        let rel = ((measured - expected) / expected).abs();
        println!(
            "schwarzschild precession measured {measured:.10} rad/orbit expected {expected:.10} rel_err {rel:.6}"
        );
        // Measured agreement is 0.42% (0.004203); assert within 0.5% rather
        // than the previous 25% factor, while keeping headroom for the
        // first-order formula's own approximation and platform rounding.
        assert!(rel < 0.005);
    }

    #[test]
    fn schwarzschild_rejects_circular_and_invalid_eccentricity() {
        for e in [0.0, 1.0, -0.1, 1.5] {
            let result = schwarzschild_precession(1.0, 10.0, 20.0, e);
            println!(
                "schwarzschild e={e} result invalid: {}",
                matches!(result, Err(AstroError::InvalidInput(_)))
            );
            assert!(matches!(result, Err(AstroError::InvalidInput(_))));
        }
    }
}
