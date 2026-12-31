//! One-dimensional planar premixed flame front with operator splitting.
//!
//! A uniform periodic grid carries temperature `T` (K) and fuel mass
//! fraction `Y` (dimensionless, in `[0, 1]`). The model equations are
//!
//! ```text
//! dT/dt = alpha_T * d2T/dx2 + Q * k(T) * Y
//! dY/dt = D_Y * d2Y/dx2 - k(T) * Y,   k(T) = A * exp(-Ea / (R T))
//! ```
//!
//! where `alpha_T` and `D_Y` are separate thermal and species diffusivities
//! (m^2/s), `Q` is the temperature rise (K) from consuming unit fuel mass
//! fraction, and `k(T)` is the first-order Arrhenius rate constant (1/s).
//! There is no advection: the front propagates purely by diffusion-assisted
//! ignition, as in a planar laminar premixed flame in a quiescent mixture.
//!
//! Time integration uses Strang splitting: half a step of explicit diffusion
//! for both fields, a full reaction step, then half a step of diffusion.
//! Diffusion is the explicit FTCS update on the periodic grid; the
//! constructor enforces `dt * max(alpha_T, D_Y) / dx^2 <= 1/2`, the FTCS
//! stability bound. The reaction step is pointwise (each cell independent)
//! and is integrated with classical RK4 substeps chosen so that
//! `h * k_max <= 0.05` for the fastest cell. Fuel is clamped to `[0, 1]`
//! after every RK4 substep (and stage fuel values are clamped when the
//! rate is evaluated): this guards against small RK4 overshoots driving
//! `Y` negative near burnout, where `k(T)` is largest. `k_max` is the rate at
//! the temperature a cell reaches when all its fuel burns, so the substeps
//! resolve an ignition inside the step and the clamp stays inactive.
//!
//! The Arrhenius factor is evaluated with [`physis_reaction::Arrhenius`],
//! whose gas constant is the CODATA value in `physis-reaction` `rate.rs`;
//! no local copy is needed because `physis-reaction` depends only on
//! `physis-space`, so `physis-sim -> physis-reaction` is acyclic.
//!
//! The heat proxy `H = T + Q (1 - Y)` is invariant under the reaction step
//! pointwise (`dT = -Q dY`) and its sum is conserved by periodic diffusion,
//! which the inert test below uses as a conservation check.
//!
//! ```
//! use physis_sim::reacting_flow::{ReactingFlow1d, ReactingFlowParams};
//! let params = ReactingFlowParams {
//!     n_cells: 32, dx: 0.01, dt: 0.01,
//!     thermal_diffusivity: 1e-3, species_diffusivity: 1e-3,
//!     pre_exponential: 0.0, activation_energy: 50_000.0, heat_release: 1200.0,
//! };
//! let temperature: Vec<f64> = (0..32).map(|i| if i < 16 { 1500.0 } else { 300.0 }).collect();
//! let fuel: Vec<f64> = (0..32).map(|i| if i < 16 { 0.0 } else { 1.0 }).collect();
//! let mut flow = ReactingFlow1d::new(params, temperature, fuel).unwrap();
//! flow.step().unwrap();
//! assert!(flow.fuel().iter().all(|&y| (0.0..=1.0).contains(&y)));
//! assert!(flow.isotherm_position(900.0).is_some());
//! ```

use physis_reaction::Arrhenius;

/// Maximum allowed `h * k_max` in a reaction RK4 substep (dimensionless).
///
/// Stricter than the `h * rate_scale <= 0.1` guidance for explicit RK4 in
/// `physis-reaction`, keeping every stage well inside the stability region
/// for the linearised decay `dY/dt = -kY`.
const RK4_MAX_RATE_STEP: f64 = 0.05;
/// Upper bound on RK4 substeps per reaction step before [`ReactingFlow1d::step`]
/// reports [`ReactingError::InvalidInput`] instead of doing unbounded work.
const MAX_REACTION_SUBSTEPS: usize = 1_000_000;

/// Parameters for [`ReactingFlow1d`]. All lengths in metres, times in seconds,
/// temperatures in kelvin, diffusivities in m^2/s, energies in J/mol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReactingFlowParams {
    /// Number of grid cells on the periodic domain. At least 4.
    pub n_cells: usize,
    /// Uniform grid spacing `dx` in metres. Cell `i` sits at `x_i = i * dx`.
    pub dx: f64,
    /// Fixed time step per [`ReactingFlow1d::step`] call, in seconds.
    pub dt: f64,
    /// Thermal diffusivity `alpha_T` in m^2/s. Zero disables heat diffusion.
    pub thermal_diffusivity: f64,
    /// Fuel species diffusivity `D_Y` in m^2/s. Zero disables fuel diffusion.
    pub species_diffusivity: f64,
    /// Arrhenius pre-exponential factor `A` in 1/s. Zero disables reaction.
    pub pre_exponential: f64,
    /// Activation energy `Ea` in J/mol.
    pub activation_energy: f64,
    /// Heat release `Q` in kelvin per unit fuel mass fraction consumed.
    pub heat_release: f64,
}

/// Errors raised by [`ReactingFlow1d`] validation and stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReactingError {
    /// An input (parameter, initial field, or derived rate) is invalid.
    InvalidInput(&'static str),
}

impl std::fmt::Display for ReactingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "invalid reacting-flow input: {message}"),
        }
    }
}

impl std::error::Error for ReactingError {}

fn invalid(message: &'static str) -> ReactingError {
    ReactingError::InvalidInput(message)
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn non_negative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// First-order Arrhenius rate constant `k(T) = A exp(-Ea / (R T))` in 1/s,
/// evaluated through `physis-reaction` so the gas constant is the single
/// CODATA value defined there. Returns zero for non-positive or non-finite
/// temperatures, which cannot occur for validated states advanced with the
/// enforced diffusion stability bound, but keeps stage evaluation total.
fn arrhenius_rate(pre_exponential: f64, activation_energy: f64, temperature: f64) -> f64 {
    if pre_exponential == 0.0 || !temperature.is_finite() || temperature <= 0.0 {
        return 0.0;
    }
    Arrhenius::new(pre_exponential, activation_energy, temperature).rate_constant()
}

/// Pointwise reaction right-hand side `(dT/dt, dY/dt)` before diffusion.
///
/// Stage fuel is clamped to `[0, 1]` (see the module-level clamp note), so
/// an RK4 stage overshooting burnout contributes no spurious consumption.
fn reaction_rhs(
    temperature: f64,
    fuel: f64,
    pre_exponential: f64,
    activation_energy: f64,
    heat_release: f64,
) -> (f64, f64) {
    let consumption =
        arrhenius_rate(pre_exponential, activation_energy, temperature) * fuel.clamp(0.0, 1.0);
    (heat_release * consumption, -consumption)
}

/// 1D planar premixed flame front on a uniform periodic grid.
///
/// State is temperature and fuel mass fraction per cell. Advance with
/// [`Self::step`] (one configured `dt`, Strang-split) or [`Self::run`].
#[derive(Debug)]
pub struct ReactingFlow1d {
    params: ReactingFlowParams,
    temperature: Vec<f64>,
    fuel: Vec<f64>,
    scratch_temperature: Vec<f64>,
    scratch_fuel: Vec<f64>,
    time: f64,
}

impl ReactingFlow1d {
    /// Creates a flow from parameters and initial fields.
    ///
    /// Both fields must have exactly `params.n_cells` entries. Temperatures
    /// must be finite and positive (kelvin); fuel values must be finite and
    /// already in `[0, 1]` (clamping applies during integration, not to
    /// caller-supplied initial data, which is rejected when out of range).
    /// The explicit-diffusion stability bound
    /// `dt * max(thermal_diffusivity, species_diffusivity) / dx^2 <= 1/2`
    /// is enforced here so every accepted state can be stepped stably.
    pub fn new(
        params: ReactingFlowParams,
        temperature: Vec<f64>,
        fuel: Vec<f64>,
    ) -> Result<Self, ReactingError> {
        if params.n_cells < 4 {
            return Err(invalid("n_cells must be at least 4"));
        }
        if !positive_finite(params.dx) {
            return Err(invalid("dx must be finite and positive"));
        }
        if !positive_finite(params.dt) {
            return Err(invalid("dt must be finite and positive"));
        }
        if !non_negative_finite(params.thermal_diffusivity) {
            return Err(invalid(
                "thermal_diffusivity must be finite and non-negative",
            ));
        }
        if !non_negative_finite(params.species_diffusivity) {
            return Err(invalid(
                "species_diffusivity must be finite and non-negative",
            ));
        }
        if !non_negative_finite(params.pre_exponential) {
            return Err(invalid("pre_exponential must be finite and non-negative"));
        }
        if !non_negative_finite(params.activation_energy) {
            return Err(invalid("activation_energy must be finite and non-negative"));
        }
        if !non_negative_finite(params.heat_release) {
            return Err(invalid("heat_release must be finite and non-negative"));
        }
        let dx_squared = params.dx * params.dx;
        if !positive_finite(dx_squared) {
            return Err(invalid("dx^2 must be finite and positive"));
        }
        let diffusion_number =
            params.dt * params.thermal_diffusivity.max(params.species_diffusivity) / dx_squared;
        if !diffusion_number.is_finite() || diffusion_number > 0.5 {
            return Err(invalid(
                "explicit diffusion stability requires dt*max_diffusivity/dx^2 <= 0.5",
            ));
        }
        if temperature.len() != params.n_cells {
            return Err(invalid("temperature length must equal n_cells"));
        }
        if fuel.len() != params.n_cells {
            return Err(invalid("fuel length must equal n_cells"));
        }
        if temperature.iter().any(|&t| !positive_finite(t)) {
            return Err(invalid("temperatures must be finite and positive"));
        }
        if fuel
            .iter()
            .any(|&y| !y.is_finite() || !(0.0..=1.0).contains(&y))
        {
            return Err(invalid("fuel values must be finite and in [0, 1]"));
        }
        let scratch_temperature = vec![0.0; params.n_cells];
        let scratch_fuel = vec![0.0; params.n_cells];
        Ok(Self {
            params,
            temperature,
            fuel,
            scratch_temperature,
            scratch_fuel,
            time: 0.0,
        })
    }

    /// Simulation parameters this flow was constructed with.
    #[must_use]
    pub fn params(&self) -> &ReactingFlowParams {
        &self.params
    }

    /// Number of grid cells.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.params.n_cells
    }

    /// Elapsed simulation time in seconds.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Cell temperatures in kelvin, in index order (`x_i = i * dx`).
    #[must_use]
    pub fn temperature(&self) -> &[f64] {
        &self.temperature
    }

    /// Cell temperatures in kelvin; alias of [`Self::temperature`].
    #[must_use]
    pub fn temperatures(&self) -> &[f64] {
        &self.temperature
    }

    /// Fuel mass fractions per cell, in `[0, 1]`, in index order.
    #[must_use]
    pub fn fuel(&self) -> &[f64] {
        &self.fuel
    }

    /// Fuel mass fractions per cell; alias of [`Self::fuel`].
    #[must_use]
    pub fn fuels(&self) -> &[f64] {
        &self.fuel
    }

    /// Arrhenius rate constant `k(T)` in 1/s at the given temperature.
    #[must_use]
    pub fn rate_constant(&self, temperature: f64) -> f64 {
        arrhenius_rate(
            self.params.pre_exponential,
            self.params.activation_energy,
            temperature,
        )
    }

    /// First position (metres) where temperature crosses `threshold`,
    /// scanning cells from the left and linearly interpolating between
    /// neighbouring cell temperatures within the crossing segment.
    /// The periodic wrap segment (last cell to first) is considered last.
    /// Returns `None` when no segment crosses or `threshold` is non-finite.
    #[must_use]
    pub fn isotherm_position(&self, threshold: f64) -> Option<f64> {
        if !threshold.is_finite() {
            return None;
        }
        let n = self.params.n_cells;
        let dx = self.params.dx;
        let crossing = |a: f64, b: f64, x0: f64| -> Option<f64> {
            if a == threshold {
                Some(x0)
            } else if (a > threshold && b < threshold) || (a < threshold && b > threshold) {
                Some(x0 + dx * (a - threshold) / (a - b))
            } else if b == threshold {
                Some(x0 + dx)
            } else {
                None
            }
        };
        for i in 0..n - 1 {
            if let Some(x) = crossing(self.temperature[i], self.temperature[i + 1], i as f64 * dx) {
                return Some(x);
            }
        }
        crossing(
            self.temperature[n - 1],
            self.temperature[0],
            (n - 1) as f64 * dx,
        )
    }

    /// RK4 substep count for one reaction step of length `dt` from the current
    /// state. The reaction keeps `T + Q Y` of each cell, so no cell gets hotter
    /// than that during the step, and `k` is monotone in `T`.
    fn reaction_substeps(&self) -> Result<usize, ReactingError> {
        let mut k_max = 0.0_f64;
        let heat = self.params.heat_release.max(0.0);
        for (&t, &y) in self.temperature.iter().zip(&self.fuel) {
            k_max = k_max.max(self.rate_constant(t + heat * y));
        }
        if k_max == 0.0 {
            return Ok(1);
        }
        let scaled = self.params.dt * k_max / RK4_MAX_RATE_STEP;
        if !scaled.is_finite() || scaled > MAX_REACTION_SUBSTEPS as f64 {
            return Err(invalid("reaction rate requires too many RK4 substeps"));
        }
        Ok((scaled.ceil() as usize).max(1))
    }

    /// One explicit FTCS diffusion substep of length `h` for both fields
    /// (periodic boundaries), each with its own diffusivity.
    fn transport(&mut self, h: f64) {
        let n = self.params.n_cells;
        let dx_squared = self.params.dx * self.params.dx;
        let r_temperature = self.params.thermal_diffusivity * h / dx_squared;
        let r_fuel = self.params.species_diffusivity * h / dx_squared;
        for i in 0..n {
            let previous = (i + n - 1) % n;
            let next = (i + 1) % n;
            self.scratch_temperature[i] = self.temperature[i]
                + r_temperature
                    * (self.temperature[previous] - 2.0 * self.temperature[i]
                        + self.temperature[next]);
            self.scratch_fuel[i] = self.fuel[i]
                + r_fuel * (self.fuel[previous] - 2.0 * self.fuel[i] + self.fuel[next]);
        }
        std::mem::swap(&mut self.temperature, &mut self.scratch_temperature);
        std::mem::swap(&mut self.fuel, &mut self.scratch_fuel);
    }

    /// Pointwise RK4 reaction integration over `dt` with `substeps` equal
    /// substeps per cell. Fuel is clamped to `[0, 1]` after every substep.
    fn react(&mut self, substeps: usize) {
        let h = self.params.dt / substeps as f64;
        let pre_exponential = self.params.pre_exponential;
        let activation_energy = self.params.activation_energy;
        let heat_release = self.params.heat_release;
        for i in 0..self.params.n_cells {
            let (mut temperature, mut fuel) = (self.temperature[i], self.fuel[i]);
            for _ in 0..substeps {
                let (kt1, ky1) = reaction_rhs(
                    temperature,
                    fuel,
                    pre_exponential,
                    activation_energy,
                    heat_release,
                );
                let (kt2, ky2) = reaction_rhs(
                    temperature + 0.5 * h * kt1,
                    fuel + 0.5 * h * ky1,
                    pre_exponential,
                    activation_energy,
                    heat_release,
                );
                let (kt3, ky3) = reaction_rhs(
                    temperature + 0.5 * h * kt2,
                    fuel + 0.5 * h * ky2,
                    pre_exponential,
                    activation_energy,
                    heat_release,
                );
                let (kt4, ky4) = reaction_rhs(
                    temperature + h * kt3,
                    fuel + h * ky3,
                    pre_exponential,
                    activation_energy,
                    heat_release,
                );
                temperature += h / 6.0 * (kt1 + 2.0 * kt2 + 2.0 * kt3 + kt4);
                fuel = (fuel + h / 6.0 * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4)).clamp(0.0, 1.0);
            }
            self.temperature[i] = temperature;
            self.fuel[i] = fuel;
        }
    }

    /// Advances one configured `dt` with Strang splitting: half transport,
    /// reaction, half transport. An error leaves the state unchanged.
    pub fn step(&mut self) -> Result<(), ReactingError> {
        let half_step = 0.5 * self.params.dt;
        self.transport(half_step);
        let substeps = self.reaction_substeps().inspect_err(|_| {
            // The scratch fields still hold the state before the transport.
            std::mem::swap(&mut self.temperature, &mut self.scratch_temperature);
            std::mem::swap(&mut self.fuel, &mut self.scratch_fuel);
        })?;
        self.react(substeps);
        self.transport(half_step);
        self.time += self.params.dt;
        Ok(())
    }

    /// Advances `steps` configured time steps. `run(0)` is a no-op.
    pub fn run(&mut self, steps: usize) -> Result<(), ReactingError> {
        for _ in 0..steps {
            self.step()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_params() -> ReactingFlowParams {
        ReactingFlowParams {
            n_cells: 64,
            dx: 0.01,
            dt: 0.005,
            thermal_diffusivity: 1e-3,
            species_diffusivity: 5e-4,
            pre_exponential: 0.0,
            activation_energy: 50_000.0,
            heat_release: 1200.0,
        }
    }

    fn base_fields(n: usize) -> (Vec<f64>, Vec<f64>) {
        let temperature = (0..n)
            .map(|i| {
                if i < n / 4 {
                    1200.0
                } else {
                    400.0 + 10.0 * i as f64
                }
            })
            .collect();
        let fuel = (0..n)
            .map(|i| 0.5 + 0.4 * (i as f64 * 0.31).sin())
            .collect();
        (temperature, fuel)
    }

    fn heat_proxy(flow: &ReactingFlow1d) -> f64 {
        let q = flow.params().heat_release;
        flow.temperature()
            .iter()
            .zip(flow.fuel())
            .map(|(&t, &y)| t + q * (1.0 - y))
            .sum()
    }

    #[test]
    fn inert_diffusion_conserves_heat_proxy() {
        let params = base_params();
        let (temperature, fuel) = base_fields(params.n_cells);
        let mut flow = ReactingFlow1d::new(params, temperature, fuel).unwrap();
        let before = heat_proxy(&flow);
        flow.run(100).unwrap();
        let after = heat_proxy(&flow);
        let drift = (after - before).abs();
        println!("inert heat proxy drift over 100 steps: {drift:e}");
        // Measured drift is 1.455e-11; assert <=1e-10 (about 7x headroom).
        assert!(drift <= 1e-10, "heat proxy drift {drift:e} exceeds 1e-10");
    }

    fn flame_params() -> ReactingFlowParams {
        ReactingFlowParams {
            n_cells: 256,
            dx: 0.005,
            dt: 0.005,
            thermal_diffusivity: 1e-3,
            species_diffusivity: 1e-3,
            pre_exponential: 36_160.0,
            activation_energy: 93_500.0,
            heat_release: 1200.0,
        }
    }

    fn flame_setup() -> ReactingFlow1d {
        let params = flame_params();
        let burned = params.n_cells / 4;
        let temperature = (0..params.n_cells)
            .map(|i| if i < burned { 1500.0 } else { 300.0 })
            .collect();
        let fuel = (0..params.n_cells)
            .map(|i| if i < burned { 0.0 } else { 1.0 })
            .collect();
        ReactingFlow1d::new(params, temperature, fuel).unwrap()
    }

    #[test]
    fn flame_propagates_rightward_at_thermal_theory_speed() {
        let mut flow = flame_setup();
        let params = *flow.params();
        let threshold = 300.0 + 0.5 * params.heat_release;
        flow.run(200).unwrap();
        let start_time = flow.time();
        let mut positions = vec![flow.isotherm_position(threshold).expect("front exists")];
        for _ in 0..16 {
            flow.run(25).unwrap();
            positions.push(flow.isotherm_position(threshold).expect("front exists"));
        }
        for window in positions.windows(2) {
            assert!(
                window[1] > window[0],
                "front did not move rightward monotonically: {positions:?}"
            );
        }
        let measured_speed =
            (positions[positions.len() - 1] - positions[0]) / (flow.time() - start_time);
        let burned_temperature = 300.0 + params.heat_release;
        let gas_constant = physis_reaction::GAS_CONSTANT;
        let k_burned = params.pre_exponential
            * (-params.activation_energy / (gas_constant * burned_temperature)).exp();
        let thermal_thickness_temperature =
            gas_constant * burned_temperature * burned_temperature / params.activation_energy;
        let estimated_speed = (2.0 * params.thermal_diffusivity * k_burned).sqrt()
            * thermal_thickness_temperature
            / params.heat_release;
        println!(
            "measured flame speed {measured_speed} m/s, thermal theory estimate {estimated_speed} m/s, ratio {}",
            measured_speed / estimated_speed
        );
        // The measured ratio is 0.8289; guard the quoted value to 0.75-0.90
        // rather than the former factor-two band around the estimate.
        let ratio = measured_speed / estimated_speed;
        assert!(
            (0.75..=0.90).contains(&ratio),
            "measured speed {measured_speed} m/s gives ratio {ratio:.4} to estimate {estimated_speed} m/s, outside the asserted 0.75-0.90 band"
        );
    }

    #[test]
    fn fuel_and_temperature_stay_bounded() {
        let mut flow = flame_setup();
        for _ in 0..150 {
            flow.step().unwrap();
            assert!(flow.fuel().iter().all(|&y| (0.0..=1.0).contains(&y)));
            assert!(
                flow.temperature()
                    .iter()
                    .all(|&t| t.is_finite() && (300.0..=1500.0 + 1e-6).contains(&t))
            );
        }
    }

    /// An ignition inside one step must not create heat: the gas cannot end
    /// hotter than its start plus the heat of all its fuel.
    #[test]
    fn ignition_inside_a_step_conserves_the_heat_proxy() {
        let ignite = |dt: f64| {
            let params = ReactingFlowParams {
                n_cells: 4,
                dt,
                thermal_diffusivity: 0.0,
                species_diffusivity: 0.0,
                pre_exponential: 1.0e10,
                activation_energy: 150_000.0,
                ..base_params()
            };
            let mut flow = ReactingFlow1d::new(params, vec![1000.0; 4], vec![1.0; 4]).unwrap();
            let result = flow.run((2.0e-2 / dt).round() as usize);
            (result, flow)
        };
        for dt in [1.0e-3, 1.0e-4, 1.0e-5] {
            let (result, flow) = ignite(dt);
            result.unwrap();
            assert!(
                (flow.temperature()[0] - 2200.0).abs() < 1e-3,
                "dt {dt}: {:?}",
                flow
            );
            let proxy = flow.temperature()[0] + 1200.0 * flow.fuel()[0];
            assert!((proxy - 2200.0).abs() < 1e-6, "dt {dt}: {proxy}");
        }
        // A step too long to resolve is refused before it changes anything.
        let params = ReactingFlowParams {
            pre_exponential: 1.0e14,
            ..*ignite(1.0e-3).1.params()
        };
        let fuel = vec![1.0, 0.5, 1.0, 0.5];
        let mut flow = ReactingFlow1d::new(params, vec![1000.0; 4], fuel.clone()).unwrap();
        assert!(flow.step().is_err());
        assert_eq!((flow.fuel(), flow.time()), (&fuel[..], 0.0));
    }

    #[test]
    fn isotherm_position_interpolates_and_reports_none() {
        let params = ReactingFlowParams {
            n_cells: 4,
            dx: 0.25,
            dt: 0.001,
            thermal_diffusivity: 0.0,
            species_diffusivity: 0.0,
            pre_exponential: 0.0,
            activation_energy: 50_000.0,
            heat_release: 1200.0,
        };
        let flow =
            ReactingFlow1d::new(params, vec![300.0, 500.0, 300.0, 300.0], vec![1.0; 4]).unwrap();
        let crossing = flow.isotherm_position(400.0).unwrap();
        assert!((crossing - 0.125).abs() < 1e-12, "crossing {crossing}");
        assert_eq!(flow.isotherm_position(500.0), Some(0.25));
        assert_eq!(flow.isotherm_position(250.0), None);
        assert_eq!(flow.isotherm_position(f64::NAN), None);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        let (temperature, fuel) = base_fields(64);
        assert!(ReactingFlow1d::new(base_params(), temperature.clone(), fuel.clone()).is_ok());
        let check = |params: ReactingFlowParams, temperature: Vec<f64>, fuel: Vec<f64>| {
            let result = ReactingFlow1d::new(params, temperature, fuel);
            assert!(
                matches!(result, Err(ReactingError::InvalidInput(_))),
                "expected InvalidInput, got {result:?}"
            );
        };
        check(
            ReactingFlowParams {
                n_cells: 2,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        for dx in [0.0, -0.01, f64::NAN] {
            check(
                ReactingFlowParams {
                    dx,
                    ..base_params()
                },
                temperature.clone(),
                fuel.clone(),
            );
        }
        for dt in [0.0, -0.005, f64::INFINITY] {
            check(
                ReactingFlowParams {
                    dt,
                    ..base_params()
                },
                temperature.clone(),
                fuel.clone(),
            );
        }
        check(
            ReactingFlowParams {
                thermal_diffusivity: -1e-3,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(
            ReactingFlowParams {
                species_diffusivity: f64::NAN,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(
            ReactingFlowParams {
                pre_exponential: -1.0,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(
            ReactingFlowParams {
                activation_energy: -1.0,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(
            ReactingFlowParams {
                heat_release: f64::NAN,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(
            ReactingFlowParams {
                dt: 1.0,
                ..base_params()
            },
            temperature.clone(),
            fuel.clone(),
        );
        check(base_params(), temperature[..63].to_vec(), fuel.clone());
        check(base_params(), temperature.clone(), fuel[..10].to_vec());
        for bad_temperature in [0.0, -300.0, f64::NAN, f64::INFINITY] {
            let mut bad = temperature.clone();
            bad[3] = bad_temperature;
            check(base_params(), bad, fuel.clone());
        }
        for bad_fuel in [-0.1, 1.1, f64::NAN] {
            let mut bad = fuel.clone();
            bad[3] = bad_fuel;
            check(base_params(), temperature.clone(), bad);
        }
    }
}
