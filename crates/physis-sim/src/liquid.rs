//! Weakly compressible smoothed particle hydrodynamics (WCSPH) in 3D.
//!
//! Equal-mass particles represent the liquid. A Wendland C2 kernel estimates
//! density, a Tait pressure law resists compression and symmetric central
//! forces exchange momentum. Zero pressure on the underdense side lets liquid
//! separate into free sheets and drops. The tank uses reflected kernel samples
//! for free-slip boundaries and hard stops half a spacing from each wall.
//!
//! Use SI units, a roughly cubic initial packing and a numerical sound speed at
//! least ten times the expected flow speed. This is a single-phase model with
//! optional cohesion, wall wetting and drag from quiescent air. Surface
//! tension is calibrated by the work required to split the reference lattice
//! across an axis-aligned plane. The contact angle sets the strength of the
//! wall images via the Young–Dupré work of adhesion. Both are approximations
//! at the particle scale. Bubbles, shock physics and droplet sizes below
//! the kernel support are outside this model's accuracy.
//!
//! ```
//! use physis_sim::liquid::{Liquid, LiquidConfig, Particle};
//! let config = LiquidConfig::water([1.0; 3], 0.05);
//! let mut liquid = Liquid::new(config, vec![Particle::at_rest([0.5; 3])]).unwrap();
//! liquid.step(0.01).unwrap();
//! assert!(liquid.particles()[0].position[2] < 0.5);
//! ```

use std::collections::HashMap;

/// Smoothing length in units of the initial spacing. Support ends at 2h.
const H: f64 = 1.2;
const MAX_STEPS: usize = 20_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    /// Particle centre in metres.
    pub position: [f64; 3],
    /// Velocity in m/s.
    pub velocity: [f64; 3],
}

impl Particle {
    pub fn at_rest(position: [f64; 3]) -> Self {
        Self {
            position,
            velocity: [0.0; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidConfig {
    /// Upper corner (metres) of a closed tank with lower corner at zero.
    pub bounds: [f64; 3],
    /// Nominal centre spacing at rest (m).
    pub spacing: f64,
    /// Reference mass density (kg/m³).
    pub rest_density: f64,
    /// Numerical sound speed (m/s) used in the pressure law.
    pub sound_speed: f64,
    /// Kinematic viscosity (m²/s).
    pub viscosity: f64,
    /// Dimensionless Monaghan damping for approaching particles.
    pub artificial_viscosity: f64,
    /// Body acceleration (m/s²).
    pub gravity: [f64; 3],
    /// Ratio of outgoing to incoming wall-normal speed, from 0 to 1.
    pub wall_restitution: f64,
    /// Surface tension in N/m. Zero disables cohesion and wetting.
    pub surface_tension: f64,
    /// Equilibrium contact angle in radians, 0 to π. Smaller attracts more.
    pub contact_angle: f64,
    /// Ambient air density in kg/m³. Zero disables aerodynamic drag.
    pub air_density: f64,
}

impl LiquidConfig {
    /// Water-like defaults with vertical gravity along negative z.
    pub fn water(bounds: [f64; 3], spacing: f64) -> Self {
        Self {
            bounds,
            spacing,
            rest_density: 1000.0,
            sound_speed: 35.0,
            viscosity: 1e-6,
            artificial_viscosity: 0.08,
            gravity: [0.0, 0.0, -9.80665],
            wall_restitution: 0.0,
            surface_tension: 0.0,
            contact_angle: std::f64::consts::FRAC_PI_2,
            air_density: 0.0,
        }
    }

    fn validate(&self, count: usize) -> Result<(), String> {
        let h = self.spacing * H;
        let mass = self.rest_density * self.spacing.powi(3) * count as f64;
        if ![h * h, 1.0 / (h * h), mass, self.sound_speed.powi(2)]
            .into_iter()
            .all(|x| x.is_normal() && x > 0.0)
            || self.spacing <= 0.0
            || self.sound_speed <= 0.0
            || self
                .bounds
                .iter()
                .any(|&b| !(2.0 * h..=1e12 * h).contains(&b) || !b.is_finite())
            || !self.gravity.iter().all(|x| x.is_finite())
            || [
                self.viscosity,
                self.artificial_viscosity,
                self.surface_tension,
                self.air_density,
            ]
            .iter()
            .any(|&v| v < 0.0 || !v.is_finite())
            || !(0.0..=1.0).contains(&self.wall_restitution)
            || !(0.0..=std::f64::consts::PI).contains(&self.contact_angle)
        {
            return Err("invalid liquid configuration, tank dimensions or particle mass".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Liquid {
    config: LiquidConfig,
    particles: Vec<Particle>,
    time: f64,
    normalization: f64,
}

impl Liquid {
    /// Particle centres must be at least half a spacing from each wall.
    pub fn new(config: LiquidConfig, mut particles: Vec<Particle>) -> Result<Self, String> {
        if particles.is_empty() {
            return Err("liquid needs at least one particle".into());
        }
        config.validate(particles.len())?;
        let margin = 0.5 * config.spacing;
        for p in &mut particles {
            for (d, x) in p.position.iter_mut().enumerate() {
                let high = config.bounds[d] - margin;
                // Computing the last lattice point as (n-0.5)*spacing can
                // round one ulp above n*spacing - spacing/2.
                if !p.velocity[d].is_finite() || !(margin.next_down()..=high.next_up()).contains(x)
                {
                    return Err("invalid liquid particle velocity or position outside tank".into());
                }
                *x = x.clamp(margin, high);
            }
        }
        let mut work = Work::new(particles.len());
        work.neighbors(&particles, &config)?;
        Ok(Self {
            config,
            particles,
            time: 0.0,
            normalization: lattice_sum(),
        })
    }

    /// A falling sphere of water above a shallow pool. The first 1920
    /// particles fill the pool. Coordinates are in metres with z up.
    pub fn splash() -> Result<Self, String> {
        let s = 0.05;
        let config = LiquidConfig::water([1.2, 0.8, 1.0], s);
        let mut particles = Vec::new();
        for k in 0..5 {
            for j in 0..16 {
                for i in 0..24 {
                    let position = [i, j, k].map(|c| (c as f64 + 0.5) * s);
                    particles.push(Particle::at_rest(position));
                }
            }
        }
        for k in -3..=3 {
            for j in -3..=3 {
                for i in -3..=3 {
                    if i * i + j * j + k * k <= 12 {
                        let position =
                            [0.6 + i as f64 * s, 0.4 + j as f64 * s, 0.72 + k as f64 * s];
                        particles.push(Particle {
                            position,
                            velocity: [0.4, 0.0, -1.0],
                        });
                    }
                }
            }
        }
        Self::new(config, particles)
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }
    pub fn config(&self) -> &LiquidConfig {
        &self.config
    }
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Total liquid mass in kilograms. Particle identity and mass stay fixed.
    pub fn mass(&self) -> f64 {
        self.config.rest_density * self.config.spacing.powi(3) * self.particles.len() as f64
    }

    /// Kernel density in kg/m³ at each particle centre. A lower value
    /// near the free surface reflects the missing fluid outside the liquid.
    pub fn densities(&self) -> Result<Vec<f64>, String> {
        let mut work = Work::new(self.particles.len());
        work.neighbors(&self.particles, &self.config)?;
        for rho in &mut work.density {
            *rho = (*rho / self.normalization) * self.config.rest_density;
            if !rho.is_finite() {
                return Err("non-finite liquid density".into());
            }
        }
        Ok(work.density)
    }

    /// Advance by `duration` seconds. Returns the number of acoustic,
    /// capillary, drag, acceleration and viscosity limited substeps. Failure leaves the
    /// original state intact. Split requests longer than 20,000 substeps.
    pub fn step(&mut self, duration: f64) -> Result<usize, String> {
        let end = self.time + duration;
        if !end.is_finite() || end <= self.time {
            return Err("liquid step must advance time by a finite positive duration".into());
        }
        let cfg = &self.config;
        let h = H * cfg.spacing;
        // The acoustic bound alone suffices to reject enormous requests.
        if duration * cfg.sound_speed / h > 0.2 * MAX_STEPS as f64 {
            return Err("liquid step exceeds substep budget".into());
        }
        let mut particles = self.particles.clone();
        let mut work = Work::new(particles.len());
        let mut elapsed = 0.0;
        let mut count = 0;
        while elapsed < duration {
            work.neighbors(&particles, cfg)?;
            let limit = work.accelerate(&particles, cfg, self.normalization)?;
            let dt = limit.min(duration - elapsed);
            if elapsed + dt <= elapsed || count >= MAX_STEPS {
                return Err("liquid substep budget exhausted".into());
            }
            for (p, accel) in particles.iter_mut().zip(&work.accel) {
                // Symplectic Euler on internal forces, exact gravity drift.
                for (d, &a) in accel.iter().enumerate() {
                    let v = &mut p.velocity[d];
                    let x = &mut p.position[d];
                    *v += dt * a;
                    *x += dt * (*v - 0.5 * dt * cfg.gravity[d]);
                    if !v.is_finite() || !x.is_finite() {
                        return Err("non-finite liquid update".into());
                    }
                    let low = cfg.spacing * 0.5;
                    let high = cfg.bounds[d] - low;
                    if *x <= low || *x >= high {
                        let outward = (*x <= low && *v < 0.0) || (*x >= high && *v > 0.0);
                        let face = x.clamp(low, high);
                        *x = face - cfg.wall_restitution * (*x - face);
                        if outward {
                            *v *= -cfg.wall_restitution;
                        }
                    }
                }
            }
            elapsed += dt;
            count += 1;
        }
        self.particles = particles;
        self.time = end;
        Ok(count)
    }
}

// Normalize the 3D Wendland kernel on the actual cubic reference lattice,
// so a full regular interior has precisely the configured rest density.
fn lattice_sum() -> f64 {
    let mut sum = 0.0;
    for i in -2..=2 {
        for j in -2..=2 {
            for k in -2..=2 {
                let q = ((i * i + j * j + k * k) as f64).sqrt() / H;
                sum += (1.0 - 0.5 * q).max(0.0).powi(4) * (1.0 + 2.0 * q);
            }
        }
    }
    sum
}

fn norm2(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

// Compactly supported pair potential -A W(t), t=r²/(2h)².
// W=(1-t)³(1+9t) has a maximum near one spacing, providing short
// range repulsion and longer range cohesion. Per unit area, separating
// two half lattices cuts Σ k W(t) / spacing² bonds (weighted). Equate
// this work to the energy of two free surfaces, 2σ, to set A.
fn cut_weight() -> f64 {
    let mut weight = 0.;
    for i in -2..=2 {
        for j in -2..=2 {
            for k in 1..=2 {
                let t = (i * i + j * j + k * k) as f64 / (4. * H * H);
                weight += k as f64 * (1. - t).max(0.).powi(3) * (1. + 9. * t);
            }
        }
    }
    weight
}

struct Pair {
    i: usize,
    j: usize,
    offset: [f64; 3],
    image: u8,
    slope: f64,
}

struct Work {
    bins: HashMap<[i64; 3], Vec<usize>>,
    dense: Vec<Vec<usize>>,
    pairs: Vec<Pair>,
    density: Vec<f64>,
    pressure: Vec<f64>,
    accel: Vec<[f64; 3]>,
    drag: Vec<f64>,
    cut: f64,
}

impl Work {
    fn new(n: usize) -> Self {
        Self {
            bins: HashMap::new(),
            dense: Vec::new(),
            pairs: Vec::new(),
            density: vec![0.0; n],
            pressure: vec![0.0; n],
            accel: vec![[0.0; 3]; n],
            drag: vec![0.0; n],
            cut: cut_weight(),
        }
    }

    fn neighbors(&mut self, particles: &[Particle], cfg: &LiquidConfig) -> Result<(), String> {
        self.pairs.clear();
        self.density.fill(1.0); // self term at q=0
        self.bins.clear();
        let support = 2.0 * H * cfg.spacing;
        // For a populated tank direct addressing avoids 27 hash lookups
        // per particle. Add a one-bin halo and reuse bin storage. Sparse
        // clouds in large domains keep a map bounded by particle count.
        let dims = cfg
            .bounds
            .map(|b| ((b / support) as usize).saturating_add(3));
        let count = dims.into_iter().try_fold(1usize, usize::checked_mul);
        if let Some(n) = count.filter(|&n| n <= particles.len().saturating_mul(4)) {
            self.dense.resize_with(n, Vec::new);
            self.dense.iter_mut().for_each(Vec::clear);
        } else {
            self.dense.clear();
        }
        let index = |[i, j, k]: [i64; 3]| {
            ((k + 1) as usize * dims[1] + (j + 1) as usize) * dims[0] + (i + 1) as usize
        };
        for (i, p) in particles.iter().enumerate() {
            let key = p.position.map(|x| (x / support).floor() as i64);
            if self.dense.is_empty() {
                self.bins.entry(key).or_default().push(i);
            } else {
                self.dense[index(key)].push(i);
            }
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let cell = [key[0] + dx, key[1] + dy, key[2] + dz];
                        let bin = if self.dense.is_empty() {
                            let Some(bin) = self.bins.get(&cell) else {
                                continue;
                            };
                            bin
                        } else {
                            &self.dense[index(cell)]
                        };
                        for &j in bin {
                            let x = p.position;
                            let y = particles[j].position;
                            let delta = [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
                            if norm2(delta) >= support * support {
                                continue;
                            }
                            if i != j && norm2(delta) == 0.0 {
                                return Err("coincident liquid particle centres".into());
                            }
                            // Reflection over a nearby wall only increases distance,
                            // so the original real-particle bins cover all images.
                            let mut mask = 0_u8;
                            let mut reflected = [0.0; 3];
                            for d in 0..3 {
                                let sum = x[d] + y[d];
                                let other = sum - 2.0 * cfg.bounds[d];
                                if sum < support || -other < support {
                                    mask |= 1 << d;
                                    reflected[d] = if sum < support { sum } else { other };
                                }
                            }
                            let mut image = mask;
                            loop {
                                let mut offset = delta;
                                for d in 0..3 {
                                    if image & (1 << d) != 0 {
                                        offset[d] = reflected[d];
                                    }
                                }
                                let r2 = norm2(offset);
                                if (i != j || image != 0) && r2 < support * support {
                                    let q = 2.0 * r2.sqrt() / support;
                                    let b = 1.0 - 0.5 * q;
                                    let weight = b.powi(4) * (1.0 + 2.0 * q);
                                    self.density[i] += weight;
                                    if i != j {
                                        self.density[j] += weight;
                                    }
                                    if self.pairs.len() >= 128 * particles.len() {
                                        return Err("too many overlapping liquid neighbors".into());
                                    }
                                    self.pairs.push(Pair {
                                        i,
                                        j,
                                        offset,
                                        image,
                                        slope: 5.0 * b.powi(3),
                                    });
                                }
                                if image == 0 {
                                    break;
                                }
                                image = (image - 1) & mask;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn accelerate(
        &mut self,
        particles: &[Particle],
        cfg: &LiquidConfig,
        normalization: f64,
    ) -> Result<f64, String> {
        let h = cfg.spacing * H;
        let c = cfg.sound_speed;
        let mut signal: f64 = 0.0;
        for (i, p) in particles.iter().enumerate() {
            self.density[i] /= normalization;
            let rho = self.density[i].max(1.0);
            // Tait law with gamma=7, expressed in units of reference density.
            self.pressure[i] = c * c / 7.0 * (rho.powi(7) - 1.0) / (rho * rho);
            signal = signal.max(c * rho.powi(3) + norm2(p.velocity).sqrt());
        }
        self.accel.fill(cfg.gravity);
        self.drag.fill(0.0);
        let capillary_rate2 = cfg.surface_tension / (cfg.rest_density * cfg.spacing.powi(3));
        let cohesion = capillary_rate2 / (self.cut * H * H);
        let affinity = 1. + cfg.contact_angle.cos();
        if cfg.air_density > 0. {
            // F = ρ_air Cd A |v|² / 2, Cd=0.47 for a sphere. Use the
            // projected area of an equal-volume sphere. Scale by kernel
            // deficit, so interior fluid has no air drag and isolated
            // particles receive the full force.
            let radius = cfg.spacing * (3. / (4. * std::f64::consts::PI)).cbrt();
            let factor = 3. * 0.47 * cfg.air_density / (8. * cfg.rest_density * radius);
            for (i, p) in particles.iter().enumerate() {
                let exposed = ((1. - self.density[i]) / (1. - normalization.recip())).clamp(0., 1.);
                let rate = factor * exposed * norm2(p.velocity).sqrt();
                self.drag[i] += rate;
                for d in 0..3 {
                    self.accel[i][d] -= rate * p.velocity[d];
                }
            }
        }
        for &Pair {
            i,
            j,
            offset,
            image,
            slope,
        } in &self.pairs
        {
            let mut relative = 0.0;
            let mut sign = [1.0; 3];
            for d in 0..3 {
                if image & (1 << d) != 0 {
                    sign[d] = -1.0;
                }
                relative +=
                    offset[d] * (particles[i].velocity[d] - sign[d] * particles[j].velocity[d]);
            }
            let r2 = norm2(offset);
            let coefficient = slope / (normalization * h * h);
            // Projected viscous diffusion in 3D (2*(dimension+2)) plus
            // artificial viscosity only for approaching fluid elements.
            let damping = 10.0 * cfg.viscosity
                + if relative < 0.0 {
                    cfg.artificial_viscosity * c * h
                } else {
                    0.0
                };
            let visc = damping / ((r2 + 0.01 * h * h) * 0.5 * (self.density[i] + self.density[j]));
            let mut force = coefficient * (self.pressure[i] + self.pressure[j] - visc * relative);
            if cohesion > 0. {
                // 2 A W'(t) / (m (2h)²) times displacement. Scaling
                // image bonds by (1 + cos θ) models wall affinity.
                let t = r2 / (4. * h * h);
                let weight = if image == 0 { 1. } else { affinity };
                force += cohesion * weight * (1. - t).powi(2) * (6. - 36. * t);
            }
            self.drag[i] += coefficient * visc * r2;
            if i != j {
                self.drag[j] += coefficient * visc * r2;
            }
            for d in 0..3 {
                let a = force * offset[d];
                self.accel[i][d] += a;
                if i != j {
                    self.accel[j][d] -= sign[d] * a;
                }
            }
        }
        // Resolve capillary waves even when net force cancels at rest.
        let mut dt = (0.2 * h / signal).min(0.1 / capillary_rate2.sqrt());
        for (&a, &drag) in self.accel.iter().zip(&self.drag) {
            let magnitude = norm2(a).sqrt();
            if !magnitude.is_finite() || !drag.is_finite() {
                return Err("non-finite liquid acceleration or drag".into());
            }
            dt = dt.min(0.2 * (h / magnitude).sqrt()).min(0.4 / drag);
        }
        Ok(dt)
    }
}
