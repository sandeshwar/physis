//! Compressible ideal gas on a Cartesian grid. The conservative
//! variables are mass, momentum and total energy per unit volume. A shared
//! HLLC flux per face captures shocks and contact discontinuities. Very strong
//! expansions can invalidate the HLLC intermediate state. Such faces use
//! the more diffusive local Lax–Friedrichs flux.
//!
//! [Gas::with_muscl] upgrades the default piecewise constant flux to limited
//! linear reconstruction. The model simulates pressure waves, including the
//! expansion after an energy release. Optional [Combustion] or [FiniteRate]
//! kinetics convert stored chemical energy into heat. Reactants and products
//! move with the gas. Optional [Gas::with_species_diffusion] adds physical
//! mixing of mass fractions. Numerical diffusion is still present, so
//! a predicted reaction front can depend on resolution. [HeatTransfer]
//! adds optional thermal conduction and grey optically thin radiation.
//! [Gas::with_viscosity] enables molecular and
//! subgrid stresses. The model omits detailed chemistry and debris. A one-cell
//! axis is homogeneous and has no faces.

mod averaged;
mod chemistry;
mod heat;
mod reconstruction;
mod viscosity;
use chemistry::Reaction;
pub use chemistry::{FiniteRate, Species};
pub use heat::HeatTransfer;
use physis_discir::KahanSum;
use std::array::from_fn;

/// Primitive gas state in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// kg/m³
    pub density: f64,
    /// Velocity components in m/s.
    pub velocity: [f64; 3],
    /// Absolute pressure in Pa.
    pub pressure: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Reflect the velocity normal to a rigid, insulated wall.
    Wall,
    /// Extrapolate the interior state with zero normal derivative.
    Open,
    /// Connect the last cell to the first cell.
    Periodic,
}

type State = [f64; 5];

impl Cell {
    pub fn still(density: f64, pressure: f64) -> Self {
        Self {
            density,
            pressure,
            velocity: [0.; 3],
        }
    }

    fn conserved(self, gamma: f64) -> State {
        let [u, v, w] = self.velocity;
        let rho = self.density;
        [
            rho,
            rho * u,
            rho * v,
            rho * w,
            self.pressure / (gamma - 1.) + 0.5 * rho * (u * u + v * v + w * w),
        ]
    }

    fn recover(u: State, gamma: f64) -> Option<Self> {
        let density = u[0];
        let velocity = from_fn(|i| u[1 + i] / density);
        let kinetic = 0.5 * (u[1] * velocity[0] + u[2] * velocity[1] + u[3] * velocity[2]);
        let pressure = (gamma - 1.) * (u[4] - kinetic);
        (density > 0.
            && pressure > 0.
            && pressure.is_finite()
            && density.is_finite()
            && velocity.iter().all(|v| v.is_finite()))
        .then_some(Self {
            density,
            velocity,
            pressure,
        })
    }

    fn sound(self, gamma: f64) -> f64 {
        (gamma * self.pressure / self.density).sqrt()
    }

    fn flux(self, state: State, axis: usize) -> State {
        let v = self.velocity[axis];
        let mut flux = state.map(|u| v * u);
        flux[axis + 1] += self.pressure;
        flux[4] += v * self.pressure;
        flux
    }
}

/// One Riemann problem in the direction of the face normal. Tangential
/// momentum is carried through its side of the contact without mixing.
fn hllc(l: Cell, r: Cell, axis: usize, gamma: f64) -> State {
    let (ul, ur) = (l.conserved(gamma), r.conserved(gamma));
    let (fl, fr) = (l.flux(ul, axis), r.flux(ur, axis));
    let (vl, vr) = (l.velocity[axis], r.velocity[axis]);
    let (al, ar) = (l.sound(gamma), r.sound(gamma));
    let sl = (vl - al).min(vr - ar);
    let sr = (vl + al).max(vr + ar);
    if sl >= 0. {
        return fl;
    }
    if sr <= 0. {
        return fr;
    }
    let dl = l.density * (sl - vl);
    let dr = r.density * (sr - vr);
    let contact = (r.pressure - l.pressure + vl * dl - vr * dr) / (dl - dr);
    let p_star = l.pressure + dl * (contact - vl);
    if sl < contact && contact < sr && p_star > 0. {
        let (s, v, u, flux, p) = if contact >= 0. {
            (sl, vl, ul, fl, l.pressure)
        } else {
            (sr, vr, ur, fr, r.pressure)
        };
        let mut star = u.map(|x| x * ((s - v) / (s - contact)));
        star[axis + 1] = star[0] * contact;
        star[4] = ((s - v) * u[4] - p * v + p_star * contact) / (s - contact);
        if Cell::recover(star, gamma).is_some() {
            return from_fn(|i| flux[i] + s * (star[i] - u[i]));
        }
    }
    let speed = sr.max(-sl);
    from_fn(|i| 0.5 * (fl[i] + fr[i] - speed * (ur[i] - ul[i])))
}

/// Idealized single-step combustion of a premixed gas. Reaction products
/// retain the same equation of state. No separate oxidizer is tracked.
/// The unburned mass fraction decays exponentially above ignition.
#[derive(Debug, Clone, Copy)]
pub struct Combustion {
    /// Specific gas constant in J/(kg K).
    pub gas_constant: f64,
    /// Ignition threshold in K.
    pub ignition: f64,
    /// Exponential reaction time in seconds.
    pub burn_time: f64,
    /// Heat released per kg of unburned mixture in J/kg.
    pub heat: f64,
}

/// A finite volume gas domain. Coordinates run from zero to the box lengths.
#[derive(Debug, Clone)]
pub struct Gas {
    shape: [usize; 3],
    spacing: [f64; 3],
    boundary: [Boundary; 3],
    gamma: f64,
    state: Vec<State>,
    reaction: Option<Reaction>,
    heat: Option<HeatTransfer>,
    viscosity: Option<viscosity::Viscosity>,
    muscl: bool,
    species_diffusivity: f64,
    radiated: KahanSum,
    time: f64,
}

impl Gas {
    /// Initialize cell centers. Use gamma = 1.4 for an ideal diatomic gas.
    pub fn from_fn(
        shape: [usize; 3],
        lengths: [f64; 3],
        gamma: f64,
        boundary: [Boundary; 3],
        mut initial: impl FnMut([f64; 3]) -> Cell,
    ) -> Result<Self, String> {
        let count = shape
            .iter()
            .try_fold(1usize, |n, &m| n.checked_mul(m))
            .filter(|n| (2..=2_097_152).contains(n))
            .ok_or("gas grid needs between 2 and 2,097,152 cells")?;
        let spacing = from_fn(|a| lengths[a] / shape[a] as f64);
        let volume = spacing.iter().product::<f64>();
        if !spacing.iter().all(|d| d.is_finite() && *d > 0.)
            || !volume.is_normal()
            || !gamma.is_finite()
            || gamma <= 1.
        {
            return Err("invalid gas box or heat capacity ratio".into());
        }
        let mut state = Vec::with_capacity(count);
        for i in 0..count {
            let index = [
                i % shape[0],
                i / shape[0] % shape[1],
                i / (shape[0] * shape[1]),
            ];
            let cell = initial(from_fn(|a| spacing[a] * (index[a] as f64 + 0.5)));
            let u = cell.conserved(gamma);
            if cell.pressure <= 0.
                || Cell::recover(u, gamma).is_none()
                || !cell.sound(gamma).is_normal()
            {
                return Err(format!(
                    "invalid or unresolved initial gas state at {index:?}"
                ));
            }
            state.push(u);
        }
        Ok(Self {
            shape,
            spacing,
            boundary,
            gamma,
            state,
            reaction: None,
            heat: None,
            viscosity: None,
            muscl: false,
            species_diffusivity: 0.,
            radiated: KahanSum::new(),
            time: 0.,
        })
    }

    /// High-pressure sphere at the center of a 1 m cube of air at rest.
    /// The pressure ratio is relative to the ambient 100 kPa.
    pub fn blast(n: usize, ratio: f64) -> Result<Self, String> {
        if n < 8 || !ratio.is_finite() || ratio <= 1. {
            return Err(
                "blast needs at least 8 cells per axis and a pressure ratio above one".into(),
            );
        }
        Self::from_fn([n; 3], [1.; 3], 1.4, [Boundary::Wall; 3], |x| {
            let inside = x.iter().map(|a| (a - 0.5).powi(2)).sum::<f64>() < 0.125_f64.powi(2);
            Cell::still(1.2, if inside { 1e5 * ratio } else { 1e5 })
        })
    }

    /// Energy in joules, including kinetic, thermal and chemical energy.
    pub fn total_energy(&self) -> f64 {
        self.totals()[4] + self.chemical_energy()
    }

    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    /// Cell states with x varying fastest.
    pub fn cells(&self) -> impl ExactSizeIterator<Item = Cell> + '_ {
        self.state
            .iter()
            .map(|&u| Cell::recover(u, self.gamma).expect("validated gas state"))
    }
    /// Integrated mass, x/y/z momenta and kinetic plus thermal energy.
    pub fn totals(&self) -> [f64; 5] {
        let mut sum = [0.; 5];
        let mut correction = [0.; 5];
        for u in &self.state {
            for i in 0..5 {
                let value = u[i] - correction[i];
                let t = sum[i] + value;
                correction[i] = (t - sum[i]) - value;
                sum[i] = t;
            }
        }
        let volume = self.spacing.iter().product::<f64>();
        sum.map(|v| v * volume)
    }

    fn outer_flux(&self, cell: Cell, a: usize, low: bool) -> State {
        if self.boundary[a] == Boundary::Open {
            return cell.flux(cell.conserved(self.gamma), a);
        }
        let mut ghost = cell;
        ghost.velocity[a] *= -1.;
        let mut out = [0.; 5];
        let f = if low {
            hllc(ghost, cell, a, self.gamma)
        } else {
            hllc(cell, ghost, a, self.gamma)
        };
        // Reflecting walls exchange only normal momentum.
        out[1 + a] = f[1 + a];
        out
    }

    /// Advance for a positive duration with adaptive internal time steps.
    /// An invalid state or work limit leaves the entire input untouched.
    pub fn step(&mut self, dt: f64) -> Result<usize, String> {
        self.step_sampled(dt, 0, &mut |_| Ok(()))
    }

    /// As [Gas::step], with equally spaced observations including both
    /// endpoints. Zero intervals disables output. A sample inside a solver
    /// step advances a private copy for the shorter interval. The observed
    /// state never feeds back into the main trajectory. The returned count
    /// includes only steps on that trajectory. An output error leaves the
    /// gas unchanged but cannot undo side effects of the observer.
    pub fn step_sampled(
        &mut self,
        dt: f64,
        intervals: u32,
        observe: &mut dyn FnMut(&Gas) -> Result<(), String>,
    ) -> Result<usize, String> {
        // Avoid allocating or updating a fourth species in one-step models.
        if self.intermediate_density().is_some() {
            self.integrate::<4>(dt, intervals, observe)
        } else {
            self.integrate::<3>(dt, intervals, observe)
        }
    }

    fn integrate<const N: usize>(
        &mut self,
        dt: f64,
        intervals: u32,
        observe: &mut dyn FnMut(&Gas) -> Result<(), String>,
    ) -> Result<usize, String> {
        let end = self.time + dt;
        if !end.is_finite() || end <= self.time {
            return Err("gas duration must be positive, finite and advance time".into());
        }
        let sample_time = |i: u32| self.time + dt * (f64::from(i) / f64::from(intervals));
        let mut frame = 1;
        if intervals > 0 {
            if intervals > 10_000 || (1..=intervals).any(|i| sample_time(i) <= sample_time(i - 1)) {
                return Err("gas sampling needs at most 10000 distinct intervals".into());
            }
            observe(self)?;
        }
        let mut state = self.state.clone();
        let mut reaction = self.reaction.clone();
        let mut radiated = self.radiated;
        let radiation = self.heat.filter(|heat| heat.absorption > 0.);
        let conduction = self.heat.filter(|heat| heat.conductivity > 0.);
        // Harmonic face density is at most twice the local density.
        // Bound all outgoing contributions independently of density contrast.
        let mixing_rate = if self.species_diffusivity > 0. {
            (0..3)
                .filter(|&a| self.shape[a] > 1)
                .map(|a| 4. * self.species_diffusivity / self.spacing[a] / self.spacing[a])
                .sum()
        } else {
            0.
        };
        let mut transport = if reaction.is_some() {
            vec![[0.; N]; state.len()]
        } else {
            Vec::new()
        };
        let mut rhs = vec![[0.; 5]; state.len()];
        let mut prim = Vec::with_capacity(state.len());
        let mut stresses = self
            .viscosity
            .map(|m| (m, viscosity::Stress::new(state.len())));
        let mut predictor = self.muscl.then(|| {
            (
                vec![Cell::still(0., 0.); state.len()],
                vec![[Cell::still(0., 0.); 2]; state.len()],
            )
        });
        let mut time = self.time;
        let mut steps = 0;
        let strides = [1, self.shape[0], self.shape[0] * self.shape[1]];
        while time < end {
            if steps >= 10_000 {
                return Err("too many gas substeps, request a shorter interval".into());
            }
            prim.clear();
            let mut fastest = [0.0_f64; 3];
            let mut minimum_density = f64::INFINITY;
            for (i, &u) in state.iter().enumerate() {
                let q = Cell::recover(u, self.gamma).ok_or("invalid gas state")?;
                // Bound acoustic speeds even if all remaining energy is released.
                let mut heated = q;
                if let Some(r) = &reaction {
                    heated.pressure += (self.gamma - 1.) * r.maximum_release(i);
                }
                let c = heated.sound(self.gamma);
                if !c.is_normal() {
                    return Err("invalid speed of sound".into());
                }
                for (a, speed) in fastest.iter_mut().enumerate() {
                    *speed = speed.max(q.velocity[a].abs() + c);
                }
                if conduction.is_some() {
                    minimum_density = minimum_density.min(q.density);
                }
                prim.push(q);
            }
            let mut rate = (0..3)
                .filter(|&a| self.shape[a] > 1)
                .map(|a| fastest[a] / self.spacing[a])
                .sum::<f64>();
            rate += mixing_rate;
            if let Some((model, stress)) = &mut stresses {
                rate += stress.prepare(self, &prim, strides, *model)?;
            }
            if let Some(heat) = conduction {
                rate += heat.conduction_rate(self, minimum_density);
            }
            let mut h = (0.45 / rate).min(end - time);
            if let Some(r) = &reaction {
                h = h.min(r.step_limit());
            }
            if !rate.is_normal() || (end - time) / h > (10_000 - steps) as f64 {
                return Err("gas CFL bound requires a shorter interval".into());
            }
            // Bracket conservative transport with two half reactions.
            // A hot cell can cool during transport. Account for that initial
            // ignition even when the final temperature is below threshold.
            let need_sample = frame < intervals && sample_time(frame) <= time + h;
            let backup =
                (reaction.is_some() || need_sample).then(|| (state.clone(), reaction.clone()));
            let mut retries = 0;
            loop {
                if time + h <= time || retries > 16 {
                    return Err("cannot resolve a positive gas state".into());
                }
                if let Some((_, stress)) = &stresses {
                    for (du, &[x, y, z, e]) in rhs.iter_mut().zip(&stress.rhs) {
                        *du = [0., x, y, z, e];
                    }
                } else {
                    rhs.fill([0.; 5]);
                }
                transport.fill([0.; N]);
                if let Some(r) = &mut reaction {
                    r.burn(&mut state, self.gamma, h * 0.5)?;
                    for (p, u) in prim.iter_mut().zip(&state) {
                        *p = Cell::recover(*u, self.gamma).ok_or("invalid heated gas")?;
                    }
                }
                // If the high-order step failed, retry with the more
                // diffusive flux in every cell to preserve conservation.
                let mut linear = predictor.as_mut().filter(|_| retries == 0);
                if let Some((mid, _)) = &mut linear {
                    self.predict(&prim, strides, h, mid);
                }
                for (a, &stride) in strides.iter().enumerate() {
                    let n = self.shape[a];
                    if n == 1 {
                        continue;
                    }
                    let faces = linear.as_mut().map(|(mid, faces)| {
                        self.reconstruct(&prim, mid, a, stride, faces);
                        faces.as_slice()
                    });
                    let conductance = conduction
                        .map(|heat| heat.conductivity / heat.gas_constant / self.spacing[a]);
                    for i in 0..state.len() {
                        let pos = i / stride % n;
                        if pos == 0 && self.boundary[a] != Boundary::Periodic {
                            let f = self.outer_flux(faces.map_or(prim[i], |f| f[i][0]), a, true);
                            if let Some(r) = &reaction {
                                let species = r.flux(i, prim[i].density, f[0] / self.spacing[a]);
                                for (change, flow) in transport[i].iter_mut().zip(species) {
                                    *change += flow;
                                }
                            }
                            for (value, flux) in rhs[i].iter_mut().zip(f) {
                                *value += flux / self.spacing[a]
                            }
                        }
                        let j = if pos + 1 < n {
                            i + stride
                        } else if self.boundary[a] == Boundary::Periodic {
                            i - (n - 1) * stride
                        } else {
                            let f = self.outer_flux(faces.map_or(prim[i], |f| f[i][1]), a, false);
                            if let Some(r) = &reaction {
                                let species = r.flux(i, prim[i].density, f[0] / self.spacing[a]);
                                for (change, flow) in transport[i].iter_mut().zip(species) {
                                    *change -= flow;
                                }
                            }
                            for (value, flux) in rhs[i].iter_mut().zip(f) {
                                *value -= flux / self.spacing[a]
                            }
                            continue;
                        };
                        let (l, r) = faces.map_or((prim[i], prim[j]), |f| (f[i][1], f[j][0]));
                        let mut flux = hllc(l, r, a, self.gamma);
                        if let Some(k) = conductance {
                            // Fourier flux from i to j. Pressure divided by
                            // density is R T, with R in the conductance.
                            flux[4] += k
                                * (prim[i].pressure / prim[i].density
                                    - prim[j].pressure / prim[j].density);
                        }
                        if let Some(r) = &reaction {
                            // Use the same mass crossing this face for the reactant.
                            let up = if flux[0] >= 0. { i } else { j };
                            let mut species =
                                r.flux(up, prim[up].density, flux[0] / self.spacing[a]);
                            if self.species_diffusivity > 0. {
                                let l = prim[i].density;
                                let r_density = prim[j].density;
                                let lo = l.min(r_density);
                                let face = lo / (0.5 + 0.5 * lo / l.max(r_density));
                                let factor = face
                                    * (self.species_diffusivity
                                        / self.spacing[a]
                                        / self.spacing[a]);
                                let left = r.flux(i, l, 1.);
                                let right = r.flux(j, r_density, 1.);
                                for k in 0..N {
                                    species[k] += factor * (left[k] - right[k]);
                                }
                            }
                            for (k, flow) in species.into_iter().take(N).enumerate() {
                                transport[i][k] -= flow;
                                transport[j][k] += flow;
                            }
                        }
                        for (k, value) in flux.into_iter().enumerate() {
                            let exchange = value / self.spacing[a];
                            rhs[i][k] -= exchange;
                            rhs[j][k] += exchange;
                        }
                    }
                }
                let update = |u: &State, du: &State| from_fn(|k| u[k] + h * du[k]);
                let valid = state.iter().zip(&rhs).enumerate().all(|(i, (u, du))| {
                    let next = update(u, du);
                    if !Cell::recover(next, self.gamma)
                        .is_some_and(|q| q.sound(self.gamma).is_normal())
                    {
                        return false;
                    }
                    // The reaction snapshot is restored on every rejected trial.
                    reaction
                        .as_mut()
                        .is_none_or(|r| r.advect(i, next[0], transport[i], h))
                });
                if !valid {
                    if let Some((initial, law)) = &backup {
                        state.clone_from(initial);
                        reaction.clone_from(law);
                    }
                    h *= 0.5;
                    retries += 1;
                    continue;
                }
                for (u, du) in state.iter_mut().zip(&rhs) {
                    *u = update(u, du);
                }
                if let Some(r) = &mut reaction {
                    r.burn(&mut state, self.gamma, h * 0.5)?;
                }
                break;
            }
            // Use the accepted time increment. A rejected trial may
            // have shortened it so the next sample is still in the future.
            while frame < intervals && sample_time(frame) <= time + h {
                let (old, law) = backup
                    .as_ref()
                    .expect("saved state for intermediate sample");
                let mut sample = Gas {
                    state: old.clone(),
                    reaction: law.clone(),
                    radiated,
                    time,
                    ..*self
                };
                sample.step(sample_time(frame) - time)?;
                observe(&sample)?;
                frame += 1;
            }
            if let Some(heat) = radiation {
                heat.radiate(
                    &mut state,
                    self.gamma,
                    self.spacing.iter().product(),
                    h,
                    &mut radiated,
                )?;
            }
            time += h;
            steps += 1;
        }
        let result = Gas {
            state,
            reaction,
            radiated,
            time: end,
            ..*self
        };
        if intervals > 0 {
            observe(&result)?;
        }
        *self = result;
        Ok(steps)
    }
}
