//! Linear lateral response of a shear building to prescribed, uniform
//! horizontal base acceleration. All units are SI. Gravity reduces each
//! storey's tangent stiffness, accounting for first-order P–Δ effects.
//! See `docs/seismic.md` for assumptions and validation.

use std::f64::consts::{PI, TAU};

fn positive(value: f64) -> bool {
    value.is_normal() && value > 0.
}

/// Ground acceleration in m/s², sampled at uniform intervals starting at t=0.
#[derive(Debug, Clone)]
pub struct Record {
    dt: f64,
    samples: Vec<f64>,
}

impl Record {
    pub fn new(dt: f64, samples: Vec<f64>) -> Result<Self, String> {
        if samples.len() < 2
            || !positive(dt)
            || !(dt * samples.len() as f64).is_finite()
            || samples.iter().any(|a| !a.is_finite())
        {
            return Err("ground motion needs a positive sample interval and at least two finite accelerations".into());
        }
        Ok(Self { dt, samples })
    }

    /// Synthetic Ricker pulse centred about 2/f seconds, with a dominant
    /// frequency in Hz and a signed peak acceleration in m/s². The pulse
    /// is the second derivative of a Gaussian displacement history.
    pub fn ricker(dt: f64, frequency: f64, peak: f64) -> Result<Self, String> {
        if !positive(dt)
            || !positive(frequency)
            || !peak.is_finite()
            || !(4e-6..=0.0625).contains(&(frequency * dt))
        {
            return Err(
                "Ricker pulse requires finite input and 16 to 250000 samples per cycle".into(),
            );
        }
        let half = (2. / (frequency * dt)).ceil() as usize;
        let samples = (0..=2 * half)
            .map(|i| {
                let s = PI * (i as f64 - half as f64) * (frequency * dt);
                peak * ((1. - 2. * s * s) * (-s * s).exp())
            })
            .collect();
        Self::new(dt, samples)
    }

    pub fn duration(&self) -> f64 {
        (self.samples.len() - 1) as f64 * self.dt
    }

    /// Linear interpolation, zero outside the record. A non-finite time
    /// yields NaN so an invalid query cannot be silently used as input.
    pub fn acceleration(&self, time: f64) -> f64 {
        if !time.is_finite() {
            return f64::NAN;
        }
        if time < 0. || time > self.duration() {
            return 0.;
        }
        if time == self.duration() {
            return self.samples[self.samples.len() - 1];
        }
        let x = time / self.dt;
        let i = (x as usize).min(self.samples.len() - 2);
        let t = (x - i as f64).clamp(0., 1.);
        (1. - t) * self.samples[i] + t * self.samples[i + 1]
    }
}

/// One rigid floor above a massless lateral spring. Number from ground up.
#[derive(Debug, Clone, Copy)]
pub struct Storey {
    /// Lumped mass at the top of this storey, kg.
    pub mass: f64,
    /// Distance from the previous floor or base, m.
    pub height: f64,
    /// Lateral stiffness before gravity effects, N/m.
    pub stiffness: f64,
}

#[derive(Debug, Clone)]
struct State {
    u: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    drift: Vec<f64>,
    ground: f64,
    shear: f64,
    input: f64,
    loss: f64,
}

impl State {
    fn new(n: usize) -> Self {
        Self {
            u: vec![0.; n],
            v: vec![0.; n],
            a: vec![0.; n],
            drift: vec![0.; n],
            ground: 0.,
            shear: 0.,
            input: 0.,
            loss: 0.,
        }
    }
}

/// Newmark average-acceleration integrator. Reuses a tridiagonal LDLᵀ
/// factorization for equal steps. No allocation during time integration.
#[derive(Debug, Clone)]
pub struct Building {
    floors: Vec<Storey>,
    k: Vec<f64>,
    alpha: f64,
    beta: f64,
    period: f64,
    dt: f64,
    diagonal: Vec<f64>,
    multiplier: Vec<f64>,
    mid: Vec<f64>,
    state: State,
    next: State,
}

impl Building {
    /// Gravity acts on all masses above each spring. The damping ratio is
    /// a fraction of critical, fitted at modes 1 and min(3, floor count).
    pub fn new(floors: &[Storey], gravity: f64, damping_ratio: f64) -> Result<Self, String> {
        let n = floors.len();
        if !(1..=4096).contains(&n)
            || !gravity.is_finite()
            || gravity < 0.
            || !(0.0..=1.0).contains(&damping_ratio)
        {
            return Err(
                "expected 1 to 4096 storeys, nonnegative gravity and a damping ratio in [0,1]"
                    .into(),
            );
        }
        let mut k = vec![0.; n + 1];
        let mut weight = 0.;
        for (i, s) in floors.iter().enumerate().rev() {
            if !positive(s.mass) || !positive(s.height) || !positive(s.stiffness) {
                return Err(format!(
                    "invalid mass, height or stiffness on storey {}",
                    i + 1
                ));
            }
            weight += gravity * s.mass;
            k[i] = s.stiffness - weight / s.height;
            if !positive(k[i]) {
                return Err(format!(
                    "gravity instability or out-of-range stiffness on storey {}",
                    i + 1
                ));
            }
        }
        let [low, high] = frequencies(floors, &k)?;
        let beta = 2. * damping_ratio / (low + high);
        let alpha = (beta * high) * low;
        Ok(Self {
            floors: floors.to_vec(),
            k,
            alpha,
            beta,
            period: TAU / low,
            dt: 0.,
            diagonal: vec![0.; n],
            multiplier: vec![0.; n],
            mid: vec![0.; n],
            state: State::new(n),
            next: State::new(n),
        })
    }

    /// Gravity-adjusted undamped fundamental period (s).
    pub fn period(&self) -> f64 {
        self.period
    }
    /// Relative to the moving base (m).
    pub fn displacements(&self) -> &[f64] {
        &self.state.u
    }
    /// Relative to the moving base (m/s).
    pub fn velocities(&self) -> &[f64] {
        &self.state.v
    }
    /// Relative to the base (m/s²). Add the ground acceleration for
    /// absolute floor acceleration.
    pub fn accelerations(&self) -> &[f64] {
        &self.state.a
    }
    /// Signed lateral displacement jump divided by storey height.
    pub fn drifts(&self) -> &[f64] {
        &self.state.drift
    }
    /// Horizontal force of the ground on the structure (N).
    pub fn base_shear(&self) -> f64 {
        self.state.shear
    }
    /// Total work of equivalent base excitation on the relative system (J).
    pub fn input_work(&self) -> f64 {
        self.state.input
    }
    /// Energy lost to structural damping (J).
    pub fn dissipated_energy(&self) -> f64 {
        self.state.loss
    }
    /// Relative kinetic energy plus gravity-adjusted elastic energy (J).
    pub fn energy(&self) -> f64 {
        self.floors
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let delta = jump(&self.state.u, i);
                0.5 * (s.mass * self.state.v[i] * self.state.v[i] + self.k[i] * delta * delta)
            })
            .sum()
    }

    /// Set the ground acceleration at the current instant. Use the first
    /// record sample here before stepping if it is nonzero. Floor positions
    /// and velocities are continuous across the change in excitation.
    pub fn set_ground_acceleration(&mut self, a0: f64) -> Result<(), String> {
        if !a0.is_finite() {
            return Err("ground acceleration must be finite".into());
        }
        for (a, next) in self.state.a.iter().zip(&mut self.next.a) {
            *next = (*a + self.state.ground) - a0;
            if !next.is_finite() {
                return Err("relative acceleration overflow".into());
            }
        }
        self.state.ground = a0;
        std::mem::swap(&mut self.next.a, &mut self.state.a);
        Ok(())
    }

    // Factor A = (1 + h alpha) M + h(h + beta) K with h = dt/2.
    // Store minus the lower bidiagonal multiplier for the two sweeps.
    fn factor(&mut self, dt: f64) -> Result<(), String> {
        if self.dt == dt {
            return Ok(());
        }
        self.dt = 0.;
        let h = 0.5 * dt;
        let scale = h * (h + self.beta);
        if !positive(scale) {
            return Err("earthquake time step outside numerical range".into());
        }
        for (i, s) in self.floors.iter().enumerate() {
            let off = scale * self.k[i];
            let mut pivot = (1. + h * self.alpha) * s.mass + scale * (self.k[i] + self.k[i + 1]);
            if i > 0 {
                self.multiplier[i] = off / self.diagonal[i - 1];
                pivot -= self.multiplier[i] * off;
            }
            if !positive(pivot) {
                return Err("ill-conditioned seismic system".into());
            }
            self.diagonal[i] = pivot;
        }
        self.dt = dt;
        Ok(())
    }

    /// Advance by dt seconds with the ground acceleration at the **end**
    /// of this step. On any error the previous physical state is retained.
    pub fn step(&mut self, dt: f64, ground: f64) -> Result<(), String> {
        if !positive(dt) || !ground.is_finite() {
            return Err("expected positive step and finite ground acceleration".into());
        }
        self.factor(dt)?;
        let h = 0.5 * dt;
        let ag = 0.5 * self.state.ground + 0.5 * ground;
        let n = self.floors.len();
        let old = &self.state;
        let v = &mut self.mid;
        // Solve for midpoint velocity. This is Newmark beta=1/4, gamma=1/2
        // for a linear system. No differences of nearly equal positions.
        for i in 0..n {
            let elastic = self.k[i] * jump(&old.u, i) - upper_force(&self.k, &old.u, i);
            v[i] = self.floors[i].mass * (old.v[i] - h * ag) - h * elastic;
            if i > 0 {
                v[i] += self.multiplier[i] * v[i - 1];
            }
        }
        for i in (0..n).rev() {
            v[i] /= self.diagonal[i];
            if i + 1 < n {
                v[i] += self.multiplier[i + 1] * v[i + 1];
            }
        }
        let next = &mut self.next;
        next.ground = ground;
        next.shear = 0.;
        let mut momentum = 0.;
        let mut loss = 0.;
        for (i, s) in self.floors.iter().enumerate() {
            next.u[i] = old.u[i] + dt * v[i];
            next.v[i] = 2. * v[i] - old.v[i];
            next.drift[i] = jump(&next.u, i) / s.height;
            momentum += s.mass * v[i];
            loss += self.alpha * s.mass * v[i] * v[i] + self.beta * self.k[i] * jump(v, i).powi(2);
        }
        next.input = old.input - dt * ag * momentum;
        next.loss = old.loss + dt * loss;
        let mut above = 0.;
        for i in (0..n).rev() {
            let bottom = self.k[i] * (jump(&next.u, i) + self.beta * jump(&next.v, i));
            let force = above - bottom - self.alpha * self.floors[i].mass * next.v[i];
            next.a[i] = force / self.floors[i].mass - ground;
            next.shear += force;
            above = bottom;
            if !next.a[i].is_finite() || !next.drift[i].is_finite() || !next.v[i].is_finite() {
                return Err("seismic response outside numerical range".into());
            }
        }
        if !next.input.is_finite() || !next.loss.is_finite() || !next.shear.is_finite() {
            return Err("seismic force or energy overflow".into());
        }
        std::mem::swap(&mut self.state, &mut self.next);
        Ok(())
    }
}

fn jump(x: &[f64], i: usize) -> f64 {
    x[i] - if i == 0 { 0. } else { x[i - 1] }
}

fn upper_force(k: &[f64], x: &[f64], i: usize) -> f64 {
    if i + 1 < x.len() {
        k[i + 1] * (x[i + 1] - x[i])
    } else {
        0.
    }
}

// Sturm count on M^(-1/2) K M^(-1/2), scaled by its maximum diagonal.
// Bisection only needs the first and at most third eigenfrequencies.
fn frequencies(floors: &[Storey], k: &[f64]) -> Result<[f64; 2], String> {
    let mut diagonal: Vec<_> = floors
        .iter()
        .enumerate()
        .map(|(i, s)| (k[i] + k[i + 1]) / s.mass)
        .collect();
    let scale = diagonal.iter().copied().fold(0., f64::max);
    if !positive(scale) {
        return Err("seismic frequencies outside numerical range".into());
    }
    let mut square = vec![0.; floors.len()];
    for i in 0..floors.len() {
        diagonal[i] /= scale;
        if i > 0 {
            square[i] = (k[i] / floors[i].mass / scale) * (k[i] / floors[i - 1].mass / scale);
        }
    }
    let mut result = [0.; 2];
    for (slot, mode) in result.iter_mut().zip([1, floors.len().min(3)]) {
        let (mut lo, mut hi) = (0., 2.);
        for _ in 0..72 {
            let x = 0.5 * (lo + hi);
            let mut count = 0;
            let mut pivot = 1.;
            for i in 0..diagonal.len() {
                pivot = diagonal[i] - x - square[i] / pivot;
                if pivot.abs() < 1e-100 {
                    pivot = -1e-100;
                }
                if pivot < 0. {
                    count += 1;
                }
            }
            if count >= mode {
                hi = x;
            } else {
                lo = x;
            }
        }
        if lo <= 1e-12 {
            return Err("ill-conditioned seismic stiffness or mass distribution".into());
        }
        *slot = scale.sqrt() * lo.sqrt();
    }
    Ok(result)
}
