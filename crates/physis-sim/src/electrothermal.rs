//! Two-way electrical conduction and transient Joule heating.
//!
//! A solid rectangular sample is clamped to a potential on its left x face
//! and grounded on the right. Other faces are electrically insulated. Heat
//! diffuses inside the sample with adiabatic exterior walls. The electrical
//! field equilibrates instantaneously compared with thermal motion. There
//! are no displacement currents, contact resistances or phase changes.
//! A homogeneous, isothermal initial state stays uniform in space. This
//! special case uses the analytic fixed-voltage temperature solution.
//!
//! Each Runge–Kutta stage solves ∇·(σ(T)∇V) = 0, deposits the resistive
//! losses in the cells on either side of each face, then advances
//! C ∂T/∂t = ∇·(k∇T) + J²/σ. SI units throughout. A one-cell z axis
//! represents a slab of the specified thickness with no z variation.
//!
//! ```
//! use physis_sim::electrothermal::{Conductor, Material};
//! let metal = Material { conductivity: 1000., coefficient: 0.004,
//!     reference: 300., thermal: 10., capacity: 2e6 };
//! let mut sample = Conductor::new([16, 16, 1], [0.01; 3], 1., |_| (metal, 300.)).unwrap();
//! let cold = sample.current();
//! sample.step(2.).unwrap();
//! assert!(sample.current() < cold);
//! assert!((sample.energy_change() - sample.heat()).abs() < 1e-9);
//! ```

use physis_discir::KahanSum;

mod electric;

/// Local properties. The electrical resistivity follows the linear law
/// (1 + coefficient × (T − reference)) / conductivity. This approximation
/// is valid only in the material's linear temperature range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// Electrical conductivity in S/m at the reference temperature.
    pub conductivity: f64,
    /// Temperature coefficient of electrical resistivity, 1/K.
    pub coefficient: f64,
    /// Reference temperature in K.
    pub reference: f64,
    /// Thermal conductivity, W/(m K). Zero disables heat exchange.
    pub thermal: f64,
    /// Volumetric heat capacity, J/(m³ K).
    pub capacity: f64,
}

fn positive(x: f64) -> bool {
    x.is_normal() && x > 0.
}

impl Material {
    fn validate(self) -> Result<(), String> {
        if !positive(self.conductivity)
            || !positive(self.reference)
            || !positive(self.capacity)
            || !self.coefficient.is_finite()
            || !self.thermal.is_finite()
            || self.thermal < 0.
        {
            return Err("invalid electrothermal material constants".into());
        }
        Ok(())
    }
}

struct Sample {
    shape: [usize; 3],
    spacing: [f64; 3],
    volume: f64,
    volts: f64,
    material: Vec<Material>,
    initial: Vec<f64>,
    thermal_weights: Vec<[f64; 3]>,
    diffusion_limit: f64,
    feedback: bool,
    uniform: bool,
}

// The operator visits each interior face exactly once. The inner loop
// traverses contiguous cells, including along transverse axes.
impl Sample {
    fn faces(&self, mut f: impl FnMut(usize, usize, usize)) {
        let count = self.material.len();
        let mut stride = 1;
        for (axis, n) in self.shape.into_iter().enumerate() {
            let width = stride * n;
            if n > 1 {
                for start in (0..count).step_by(width) {
                    for i in start..start + width - stride {
                        f(i, i + stride, axis);
                    }
                }
            }
            stride = width;
        }
    }

    fn thermal_setup(&mut self) -> Result<(), String> {
        let mut rates = vec![0.; self.material.len()];
        let mut weights = vec![[0.; 3]; rates.len()];
        self.faces(|i, j, a| {
            let (x, y) = (self.material[i].thermal, self.material[j].thermal);
            if x > 0. && y > 0. {
                let w = x.min(y) / (0.5 + 0.5 * x.min(y) / x.max(y)) / self.spacing[a].powi(2);
                weights[i][a] = w;
                rates[i] += w;
                rates[j] += w;
            }
        });
        let mut rate: f64 = 0.;
        for (&r, m) in rates.iter().zip(&self.material) {
            let local = r / m.capacity;
            if !local.is_finite() {
                return Err("thermal diffusivity out of range".into());
            }
            rate = rate.max(local);
        }
        self.thermal_weights = weights;
        self.diffusion_limit = 0.85 / rate;
        Ok(())
    }

    fn rhs(&self, state: &State, slope: &mut [f64]) -> Result<f64, String> {
        slope.copy_from_slice(&state.heating);
        self.faces(|i, j, a| {
            let exchange =
                self.thermal_weights[i][a] * (state.temperature[j] - state.temperature[i]);
            slope[i] += exchange;
            slope[j] -= exchange;
        });
        // In addition to the explicit diffusion bound, resolve electrical
        // feedback by limiting relative changes of resistivity to ~1%.
        let mut limit = self.diffusion_limit;
        for (i, (s, m)) in slope.iter_mut().zip(&self.material).enumerate() {
            *s /= m.capacity;
            let rate = (m.coefficient * *s).abs()
                / (1. + m.coefficient * (state.temperature[i] - m.reference));
            if !s.is_finite() || !rate.is_finite() {
                return Err("electrothermal source out of range".into());
            }
            limit = limit.min(0.01 / rate);
        }
        Ok(limit)
    }

    fn energy_change(&self, state: &State) -> f64 {
        KahanSum::sum_of(
            self.material.iter().enumerate().map(|(i, m)| {
                (state.temperature[i] - self.initial[i]) * (m.capacity * self.volume)
            }),
        )
    }
}

#[derive(Clone)]
struct State {
    temperature: Vec<f64>,
    potential: Vec<f64>,
    heating: Vec<f64>,
    current: f64,
}

/// Fixed-voltage electrothermal sample. Fields use x-fastest cell order.
pub struct Conductor {
    sample: Sample,
    state: State,
    electric: electric::Workspace,
    time: f64,
    heat: KahanSum,
}

impl Conductor {
    /// Initialize cells by integer index, each with material and temperature
    /// in K. Lengths specify the entire sample in metres along each axis.
    pub fn new(
        shape: [usize; 3],
        lengths: [f64; 3],
        volts: f64,
        mut initial: impl FnMut([usize; 3]) -> (Material, f64),
    ) -> Result<Self, String> {
        let count = shape
            .into_iter()
            .try_fold(1_usize, usize::checked_mul)
            .filter(|n| (1..=1_048_576).contains(n))
            .ok_or("invalid electrothermal grid size")?;
        let spacing = std::array::from_fn(|a| lengths[a] / shape[a] as f64);
        let volume = spacing.iter().product::<f64>();
        if !volts.is_finite()
            || !positive(volume)
            || spacing.iter().any(|&h| !positive(h) || !positive(h * h))
        {
            return Err("invalid electrothermal lengths or voltage".into());
        }
        let mut material = Vec::with_capacity(count);
        let mut temperature = Vec::with_capacity(count);
        let mut potential = Vec::with_capacity(count);
        for i in 0..count {
            let x = i % shape[0];
            let (m, t) = initial([x, i / shape[0] % shape[1], i / shape[0] / shape[1]]);
            m.validate()?;
            material.push(m);
            temperature.push(t);
            potential.push(volts * (1. - (x as f64 + 0.5) / shape[0] as f64));
        }
        let mut sample = Sample {
            shape,
            spacing,
            volume,
            volts,
            uniform: material.iter().all(|m| m == &material[0])
                && temperature.iter().all(|t| t == &temperature[0]),
            feedback: material.iter().any(|m| m.coefficient != 0.),
            material,
            initial: temperature.clone(),
            thermal_weights: Vec::new(),
            diffusion_limit: f64::INFINITY,
        };
        if !sample.uniform {
            sample.thermal_setup()?;
        }
        let mut state = State {
            temperature,
            potential,
            heating: vec![0.; count],
            current: 0.,
        };
        let mut electric = electric::Workspace::default();
        electric.solve(&sample, &mut state)?;
        Ok(Self {
            sample,
            state,
            electric,
            time: 0.,
            heat: KahanSum::new(),
        })
    }

    /// Time since initialization in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }
    /// Net current entering the left face, in amperes.
    pub fn current(&self) -> f64 {
        self.state.current
    }
    /// Power supplied by the voltage source, in watts.
    pub fn power(&self) -> f64 {
        self.current() * self.sample.volts
    }
    /// Time-integrated electrical work in joules.
    pub fn heat(&self) -> f64 {
        self.heat.value()
    }
    /// Thermal energy gain in joules, evaluated independently of source work.
    pub fn energy_change(&self) -> f64 {
        self.sample.energy_change(&self.state)
    }
    /// Cell temperatures in kelvin.
    pub fn temperatures(&self) -> &[f64] {
        &self.state.temperature
    }
    /// Cell voltages relative to ground.
    pub fn potentials(&self) -> &[f64] {
        &self.state.potential
    }
    /// Local Joule heating rate in W/m³.
    pub fn heating(&self) -> &[f64] {
        &self.state.heating
    }

    // Let D = 1 + α(T - T_ref). At fixed E, C dT/dt = σ_ref E²/D.
    // Thus D² is linear in time. Evaluate from the initial condition so
    // repeated samples do not accumulate time-discretization error.
    fn uniform_step(&mut self, end: f64) -> Result<usize, String> {
        let sample = &self.sample;
        let start = sample.initial[0];
        let m = sample.material[0];
        let d0 = 1. + m.coefficient * (start - m.reference);
        let field = sample.volts / (sample.shape[0] as f64 * sample.spacing[0]);
        let amount = field * m.conductivity * field / m.capacity * end;
        let d = (d0 * d0 + 2. * m.coefficient * amount).sqrt();
        let average = 0.5 * (d + d0);
        let temperature = start + amount / average;
        let density = field * m.conductivity / d;
        let heating = field * density;
        let current = density
            * (sample.volume / sample.spacing[0])
            * (sample.shape[1] * sample.shape[2]) as f64;
        let work = sample.volts * current * end * (d / average);
        if !positive(d)
            || !positive(temperature)
            || !work.is_finite()
            || !heating.is_finite()
            || !current.is_finite()
            || !(m.capacity * sample.volume * (temperature - start) * sample.initial.len() as f64)
                .is_finite()
            || (sample.volts != 0. && !positive(heating))
        {
            return Err("runaway or unresolved uniform electrothermal solution".into());
        }
        // The linear potential remains the same at every temperature.
        self.state.temperature.fill(temperature);
        self.state.heating.fill(heating);
        self.state.current = current;
        self.time = end;
        self.heat.reset();
        self.heat.add(work);
        Ok(1)
    }

    /// Advance a requested interval with adaptive two-stage SSPRK2 and return
    /// the substep count. A failure leaves all observable state unchanged.
    pub fn step(&mut self, seconds: f64) -> Result<usize, String> {
        let end = self.time + seconds;
        if end <= self.time || !end.is_finite() {
            return Err("expected a positive representable duration".into());
        }
        if self.sample.uniform {
            return self.uniform_step(end);
        }
        let sample = &self.sample;
        if seconds / sample.diffusion_limit > 100_000. {
            return Err("electrothermal diffusion step limit, reduce duration".into());
        }
        let mut state = self.state.clone();
        let mut predicted = state.clone();
        let mut slope = vec![0.; state.temperature.len()];
        let mut time = self.time;
        let mut steps = 0;
        let mut heat = self.heat;
        while time < end {
            let dt = sample.rhs(&state, &mut slope)?.min(end - time);
            if steps >= 100_000 || time + dt <= time {
                return Err("electrothermal step limit, reduce duration".into());
            }
            for ((t, &old), &s) in predicted
                .temperature
                .iter_mut()
                .zip(&state.temperature)
                .zip(&slope)
            {
                *t = old + dt * s;
            }
            // Constant conductivity needs only the initial
            // electrical solve. Temperatures still advance at both stages.
            if sample.feedback {
                predicted.potential.copy_from_slice(&state.potential);
                self.electric.solve(sample, &mut predicted)?;
            }
            sample.rhs(&predicted, &mut slope)?;
            heat.add(dt * (0.5 * state.current + 0.5 * predicted.current) * sample.volts);
            for ((t, &p), &s) in state
                .temperature
                .iter_mut()
                .zip(&predicted.temperature)
                .zip(&slope)
            {
                *t += 0.5 * ((p - *t) + dt * s);
            }
            if sample.feedback {
                state.potential.copy_from_slice(&predicted.potential);
                self.electric.solve(sample, &mut state)?;
            } else if !state.temperature.iter().copied().all(positive) {
                return Err("nonpositive or unresolved temperature".into());
            }
            time += dt;
            steps += 1;
        }
        if !heat.value().is_finite() || !sample.energy_change(&state).is_finite() {
            return Err("electrothermal energy out of range".into());
        }
        self.state = state;
        self.heat = heat;
        self.time = end;
        Ok(steps)
    }
}
