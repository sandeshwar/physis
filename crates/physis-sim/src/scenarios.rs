//! Reduced coupled scenarios: rain to flood load, shaking to roof motion,
//! load shedding, slope saturation, gust displacement, a temperature-
//! dependent ecosystem, orbital heating, and wind-biased fire spread.
//!
//! Honesty scope. Every function in this module is a deliberately reduced
//! toy coupling: one to four state variables, prescribed forcing, and
//! constant hand-set parameters. Each scenario demonstrates the direction
//! of an interaction and carries an internal balance or analytic check
//! (mass, load equilibrium, an equilibrium deflection, or an integral
//! identity). None of these is a validated forecast. As stated in
//! `docs/environment.md`, predictive use at a real site requires measured
//! boundary conditions, calibrated parameters, convergence studies, and
//! comparisons against independent observations; none of that is provided
//! here. Parameters are in SI units unless a function says otherwise.
//!
//! Coupling graph execution. `coastal_flooding` and
//! `ocean_ecosystem` execute internally through the Jacobi
//! exchange driver in `physis_runtime::coupling::run_exchange`:
//! each scenario is split into `Participant`s that consume frozen
//! exchange fields from the previous round and offer new fields
//! for the next round, with one exchange round per internal RK4
//! step so the participant stepping reproduces the original
//! direct-loop numerics (see the per-scenario notes). Every other
//! scenario in this module still executes on its direct path.

use physis_runtime::coupling::{CouplingError, Participant, run_exchange};
use std::f64::consts::{PI, TAU};
use std::fmt::{Display, Error as FmtError, Formatter};

/// Defined standard gravity: 9.80665 m/s^2 exact by definition.
const GRAVITY: f64 = 9.80665;
/// Density of liquid water in kg/m^3, used for hydrostatic loads.
const WATER_DENSITY: f64 = 1000.0;
/// Moisture-threshold bonus per m/s of wind for the downwind neighbour
/// in the wildfire scenario (fraction per (m/s)).
const DOWNWIND_MOISTURE_BONUS_PER_SPEED: f64 = 0.02;
/// Eclipse half-angle in radians for the planetary scenario. The planet
/// receives no stellar flux within this angle of superior conjunction.
const ECLIPSE_HALF_ANGLE_RAD: f64 = 0.10;
/// Exchange field carrying the coastal surface-water depth (m) from
/// the rain/runoff participant to the structure-load participant.
const COASTAL_DEPTH_FIELD: &str = "coastal.water_depth";
/// Exchange field carrying the ocean-column growth coefficients
/// (1/s, one per cell) from the ecosystem participant to the water
/// column participant.
const OCEAN_GROWTH_FIELD: &str = "ocean.growth_rates";

/// Read one scalar checkpoint field, requiring exactly one finite
/// value under `name`.
fn scalar_checkpoint_field(
    fields: &[(String, Vec<f64>)],
    name: &str,
    participant: &str,
) -> Result<f64, CouplingError> {
    let values = fields
        .iter()
        .find(|(field_name, _)| field_name == name)
        .map(|(_, values)| values)
        .ok_or_else(|| {
            CouplingError::ExchangeFailed(format!(
                "participant {participant} missing checkpoint field {name}"
            ))
        })?;
    if values.len() != 1 {
        return Err(CouplingError::DimensionMismatch(format!(
            "participant {participant} checkpoint field {name} has {} values, expected 1",
            values.len()
        )));
    }
    let value = values[0];
    if !value.is_finite() {
        return Err(CouplingError::ExchangeFailed(format!(
            "participant {participant} checkpoint field {name} is non-finite"
        )));
    }
    Ok(value)
}

/// Read one vector checkpoint field, requiring `expected` finite
/// values under `name`.
fn vector_checkpoint_field(
    fields: &[(String, Vec<f64>)],
    name: &str,
    participant: &str,
    expected: usize,
) -> Result<Vec<f64>, CouplingError> {
    let values = fields
        .iter()
        .find(|(field_name, _)| field_name == name)
        .map(|(_, values)| values)
        .ok_or_else(|| {
            CouplingError::ExchangeFailed(format!(
                "participant {participant} missing checkpoint field {name}"
            ))
        })?;
    if values.len() != expected {
        return Err(CouplingError::DimensionMismatch(format!(
            "participant {participant} checkpoint field {name} has {} values, expected {expected}",
            values.len()
        )));
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(CouplingError::ExchangeFailed(format!(
            "participant {participant} checkpoint field {name} has a non-finite value at index {index}"
        )));
    }
    Ok(values.clone())
}

fn invalid(message: String) -> ScenarioError {
    ScenarioError::InvalidInput(message)
}

fn require_finite(name: &str, value: f64) -> Result<(), ScenarioError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be finite")))
    }
}

fn require_positive(name: &str, value: f64) -> Result<(), ScenarioError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be positive and finite")))
    }
}

fn require_nonnegative(name: &str, value: f64) -> Result<(), ScenarioError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be nonnegative and finite")))
    }
}

/// Error returned by scenario validation.
#[derive(Clone, Debug, PartialEq)]
pub enum ScenarioError {
    /// An input violated a documented precondition.
    InvalidInput(String),
}

impl Display for ScenarioError {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), FmtError> {
        match self {
            ScenarioError::InvalidInput(message) => {
                write!(f, "invalid scenario input: {message}")
            }
        }
    }
}

impl std::error::Error for ScenarioError {}

/// Report for [`coastal_flooding`]. Depths are in metres and forces in N.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoastalFloodingReport {
    /// Largest surface-water depth reached, m.
    pub peak_depth_m: f64,
    /// Surface-water depth at the end of the run, m.
    pub final_depth_m: f64,
    /// Peak hydrostatic pressure at the wall base, rho g h_peak, Pa.
    pub peak_pressure_pa: f64,
    /// Peak resultant hydrostatic force on a vertical wall of the given
    /// width, 0.5 rho g h_peak^2 width, N.
    pub peak_force_n: f64,
    /// Total rainfall depth, rainfall_rate times duration, m.
    pub total_rainfall_depth_m: f64,
    /// Cumulative depth lost to infiltration, m.
    pub total_infiltrated_depth_m: f64,
    /// Cumulative depth lost to linear runoff, m.
    pub total_runoff_depth_m: f64,
    /// Balance residual: final minus initial depth minus (rain minus
    /// infiltration minus runoff). Zero up to rounding.
    pub conservation_error_m: f64,
}

/// Rain, infiltration, and runoff state for [`coastal_flooding`],
/// expressed as a coupling [`Participant`].
///
/// `step` is the original RK4 update of the direct implementation,
/// moved verbatim: one call advances `[depth, cumulative
/// infiltration, cumulative runoff]` by `dt` with the same
/// throttled-infiltration derivative, then offers the new depth
/// under [`COASTAL_DEPTH_FIELD`] for the structure participant.
/// The driver calls it once per exchange round with `dt` equal to
/// the scenario's internal step (`stable_dt` is that step), so the
/// sequence of states is the original one.
struct RainRunoffParticipant {
    rainfall_rate: f64,
    infiltration_rate: f64,
    runoff_rate: f64,
    stable_dt_value: f64,
    state: [f64; 3],
    peak_depth_m: f64,
}

impl RainRunoffParticipant {
    fn new(
        rainfall_rate: f64,
        infiltration_rate: f64,
        runoff_rate: f64,
        initial_depth_m: f64,
        stable_dt: f64,
    ) -> Self {
        Self {
            rainfall_rate,
            infiltration_rate,
            runoff_rate,
            stable_dt_value: stable_dt,
            state: [initial_depth_m, 0.0, 0.0],
            peak_depth_m: initial_depth_m,
        }
    }

    fn deriv(state: [f64; 3], rain: f64, infiltration: f64, runoff: f64) -> [f64; 3] {
        let depth_positive = state[0].max(0.0);
        let (infiltrated_now, net) = if state[0] <= 0.0 && rain < infiltration {
            (rain, 0.0)
        } else {
            (infiltration, rain - infiltration - runoff * depth_positive)
        };
        [net, infiltrated_now, runoff * depth_positive]
    }

    fn depth(&self) -> f64 {
        self.state[0]
    }

    fn cumulative_infiltration(&self) -> f64 {
        self.state[1]
    }

    fn cumulative_runoff(&self) -> f64 {
        self.state[2]
    }

    fn peak_depth_m(&self) -> f64 {
        self.peak_depth_m
    }
}

impl Participant for RainRunoffParticipant {
    fn id(&self) -> &str {
        "rain_runoff"
    }

    fn stable_dt(&self) -> f64 {
        self.stable_dt_value
    }

    fn step(
        &mut self,
        dt: f64,
        _exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant rain_runoff step dt must be positive and finite, got {dt}"
            )));
        }
        let k1 = Self::deriv(
            self.state,
            self.rainfall_rate,
            self.infiltration_rate,
            self.runoff_rate,
        );
        let s2 = std::array::from_fn(|i| self.state[i] + 0.5 * dt * k1[i]);
        let k2 = Self::deriv(
            s2,
            self.rainfall_rate,
            self.infiltration_rate,
            self.runoff_rate,
        );
        let s3 = std::array::from_fn(|i| self.state[i] + 0.5 * dt * k2[i]);
        let k3 = Self::deriv(
            s3,
            self.rainfall_rate,
            self.infiltration_rate,
            self.runoff_rate,
        );
        let s4 = std::array::from_fn(|i| self.state[i] + dt * k3[i]);
        let k4 = Self::deriv(
            s4,
            self.rainfall_rate,
            self.infiltration_rate,
            self.runoff_rate,
        );
        for ((((value, a), b), c), d) in self.state.iter_mut().zip(k1).zip(k2).zip(k3).zip(k4) {
            *value += dt / 6.0 * (a + 2.0 * b + 2.0 * c + d);
        }
        self.peak_depth_m = self.peak_depth_m.max(self.state[0]);
        Ok(vec![(COASTAL_DEPTH_FIELD.to_string(), vec![self.state[0]])])
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        vec![
            ("rain_runoff.depth".to_string(), vec![self.state[0]]),
            (
                "rain_runoff.cumulative_infiltration".to_string(),
                vec![self.state[1]],
            ),
            (
                "rain_runoff.cumulative_runoff".to_string(),
                vec![self.state[2]],
            ),
            (
                "rain_runoff.peak_depth_m".to_string(),
                vec![self.peak_depth_m],
            ),
        ]
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        let depth = scalar_checkpoint_field(fields, "rain_runoff.depth", "rain_runoff")?;
        let infiltration =
            scalar_checkpoint_field(fields, "rain_runoff.cumulative_infiltration", "rain_runoff")?;
        let runoff =
            scalar_checkpoint_field(fields, "rain_runoff.cumulative_runoff", "rain_runoff")?;
        let peak = scalar_checkpoint_field(fields, "rain_runoff.peak_depth_m", "rain_runoff")?;
        self.state = [depth, infiltration, runoff];
        self.peak_depth_m = peak;
        Ok(())
    }
}

/// Wall hydrostatic load for [`coastal_flooding`], expressed as a
/// coupling [`Participant`].
///
/// The participant carries no evolving physical state: `step`
/// consumes the exchanged [`COASTAL_DEPTH_FIELD`] depth and
/// records the peak depth seen together with the hydrostatic
/// pressure `rho g h_peak` and resultant `0.5 rho g h_peak^2
/// width` at that peak, using the same formulas as the direct
/// implementation. Peaks are checkpoint fields, so a rolled-back
/// round also rolls back the recorded peaks. Because exchange is
/// Jacobi (fields frozen per round), the depth offered after the
/// final rain step is only consumed in a would-be next round;
/// `coastal_flooding` drains that last field through
/// `record_depth` after the exchange so the recorded peak covers
/// every step-end depth exactly as the direct loop did.
struct StructureLoadParticipant {
    wall_width_m: f64,
    stable_dt_value: f64,
    peak_depth_m: f64,
    peak_pressure_pa: f64,
    peak_force_n: f64,
}

impl StructureLoadParticipant {
    fn new(wall_width_m: f64, initial_depth_m: f64, stable_dt: f64) -> Self {
        let peak_pressure_pa = WATER_DENSITY * GRAVITY * initial_depth_m;
        Self {
            wall_width_m,
            stable_dt_value: stable_dt,
            peak_depth_m: initial_depth_m,
            peak_pressure_pa,
            peak_force_n: 0.5 * peak_pressure_pa * initial_depth_m * wall_width_m,
        }
    }

    fn record_depth(&mut self, depth: f64) {
        if depth > self.peak_depth_m {
            self.peak_depth_m = depth;
            self.peak_pressure_pa = WATER_DENSITY * GRAVITY * depth;
            self.peak_force_n = 0.5 * self.peak_pressure_pa * depth * self.wall_width_m;
        }
    }

    fn peak_depth_m(&self) -> f64 {
        self.peak_depth_m
    }

    fn peak_pressure_pa(&self) -> f64 {
        self.peak_pressure_pa
    }

    fn peak_force_n(&self) -> f64 {
        self.peak_force_n
    }
}

impl Participant for StructureLoadParticipant {
    fn id(&self) -> &str {
        "structure_load"
    }

    fn stable_dt(&self) -> f64 {
        self.stable_dt_value
    }

    fn step(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant structure_load step dt must be positive and finite, got {dt}"
            )));
        }
        if let Some((_, values)) = exchange
            .iter()
            .find(|(name, _)| name == COASTAL_DEPTH_FIELD)
        {
            if values.len() != 1 {
                return Err(CouplingError::DimensionMismatch(format!(
                    "participant structure_load got {} values for {COASTAL_DEPTH_FIELD}, expected 1",
                    values.len()
                )));
            }
            let depth = values[0];
            if !depth.is_finite() {
                return Err(CouplingError::ExchangeFailed(
                    "participant structure_load got a non-finite exchanged depth".to_string(),
                ));
            }
            self.record_depth(depth);
        }
        Ok(vec![
            (
                "structure_load.peak_pressure_pa".to_string(),
                vec![self.peak_pressure_pa],
            ),
            (
                "structure_load.peak_force_n".to_string(),
                vec![self.peak_force_n],
            ),
        ])
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        vec![
            (
                "structure_load.peak_depth_m".to_string(),
                vec![self.peak_depth_m],
            ),
            (
                "structure_load.peak_pressure_pa".to_string(),
                vec![self.peak_pressure_pa],
            ),
            (
                "structure_load.peak_force_n".to_string(),
                vec![self.peak_force_n],
            ),
        ]
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        let peak_depth =
            scalar_checkpoint_field(fields, "structure_load.peak_depth_m", "structure_load")?;
        let peak_pressure =
            scalar_checkpoint_field(fields, "structure_load.peak_pressure_pa", "structure_load")?;
        let peak_force =
            scalar_checkpoint_field(fields, "structure_load.peak_force_n", "structure_load")?;
        self.peak_depth_m = peak_depth;
        self.peak_pressure_pa = peak_pressure;
        self.peak_force_n = peak_force;
        Ok(())
    }
}

/// Bucket chain: rainfall fills a surface-water store that infiltrates
/// at a constant rate and drains by linear runoff, then loads a wall.
///
/// State: depth h, cumulative infiltration, cumulative runoff. With
/// rates in m/s, dh/dt = rain - infiltration - k h while wet, and
/// dh/dt = 0 (infiltration throttled to the rainfall supply) on a dry
/// bed when rain is below the infiltration capacity. Integrated by RK4
/// on a fine grid. For constant wet rates the closed form is
/// h(t) = h_inf + (h0 - h_inf) exp(-k t) with h_inf = (rain - inf)/k.
/// The hydrostatic resultant on a vertical wall follows the standard
/// 0.5 rho g h^2 per unit width. Terrain, waves, and wall response are
/// unresolved; this is the chain rain to depth to load only.
///
/// Execution goes through the coupling graph: one exchange round
/// per internal RK4 step between [`RainRunoffParticipant`] (which
/// offers the depth field) and [`StructureLoadParticipant`]
/// (which records the peak pressure and force from that field).
/// The coupling is one-way, so the Jacobi one-round lag affects
/// only when the diagnostic structure participant sees a depth,
/// not the rain state evolution; the final offered depth is
/// drained after the exchange (see the structure participant
/// docs), keeping the report identical to the direct loop.
pub fn coastal_flooding(
    rainfall_rate: f64,
    duration_s: f64,
    infiltration_rate: f64,
    runoff_rate: f64,
    wall_width_m: f64,
    initial_depth_m: f64,
) -> Result<CoastalFloodingReport, ScenarioError> {
    require_nonnegative("rainfall_rate", rainfall_rate)?;
    require_positive("duration_s", duration_s)?;
    require_nonnegative("infiltration_rate", infiltration_rate)?;
    require_nonnegative("runoff_rate", runoff_rate)?;
    require_positive("wall_width_m", wall_width_m)?;
    require_nonnegative("initial_depth_m", initial_depth_m)?;

    let by_duration = (duration_s / 0.05).ceil() as usize;
    let by_decay = (runoff_rate * duration_s / 0.05).ceil() as usize;
    let steps = by_duration.max(by_decay).clamp(200, 500_000);
    let dt = duration_s / steps as f64;
    let mut rain = RainRunoffParticipant::new(
        rainfall_rate,
        infiltration_rate,
        runoff_rate,
        initial_depth_m,
        dt,
    );
    let mut structure = StructureLoadParticipant::new(wall_width_m, initial_depth_m, dt);
    let mut participants: [&mut dyn Participant; 2] = [&mut rain, &mut structure];
    run_exchange(
        &mut participants,
        dt,
        steps,
        &[COASTAL_DEPTH_FIELD.to_string()],
    )
    .map_err(|error| invalid(format!("coastal coupling exchange failed: {error}")))?;
    // The depth offered after the final rain step is carried by
    // the last (unconsumed) pending exchange field, since Jacobi
    // rounds consume the previous round's fields. Drain it into
    // the structure participant so its recorded peak covers the
    // final step-end depth, exactly as the direct loop's peak did.
    structure.record_depth(rain.depth());
    debug_assert_eq!(structure.peak_depth_m(), rain.peak_depth_m());
    let total_rainfall = rainfall_rate * duration_s;
    let conservation_error = (rain.depth() - initial_depth_m)
        - (total_rainfall - rain.cumulative_infiltration() - rain.cumulative_runoff());
    Ok(CoastalFloodingReport {
        peak_depth_m: structure.peak_depth_m(),
        final_depth_m: rain.depth(),
        peak_pressure_pa: structure.peak_pressure_pa(),
        peak_force_n: structure.peak_force_n(),
        total_rainfall_depth_m: total_rainfall,
        total_infiltrated_depth_m: rain.cumulative_infiltration(),
        total_runoff_depth_m: rain.cumulative_runoff(),
        conservation_error_m: conservation_error,
    })
}
/// Report for [`earthquake_response`]. Displacements are relative to the
/// moving base, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthquakeResponseReport {
    /// Largest absolute relative displacement over the run, m.
    pub peak_displacement_m: f64,
    /// Largest absolute relative velocity over the run, m/s.
    pub peak_velocity_m_per_s: f64,
    /// Relative displacement at the last sample, m.
    pub final_displacement_m: f64,
    /// Mean relative displacement over the second half of the record, m.
    /// For a constant ground acceleration this tends to the static value
    /// -a/omega^2 once transients decay.
    pub terminal_mean_displacement_m: f64,
    /// Mean ground acceleration over the second half of the record, m/s^2.
    pub terminal_mean_ground_acceleration_m_per_s2: f64,
    /// Static relative displacement for the terminal mean acceleration,
    /// -a_mean/omega^2, m.
    pub equilibrium_displacement_m: f64,
    /// Undamped natural frequency sqrt(k/m), rad/s.
    pub natural_frequency_rad_per_s: f64,
}

fn ground_acceleration(samples: &[f64], sample_dt: f64, time: f64) -> f64 {
    if time <= 0.0 {
        return samples[0];
    }
    let duration = (samples.len() - 1) as f64 * sample_dt;
    if time >= duration {
        return *samples.last().unwrap_or(&0.0);
    }
    let x = time / sample_dt;
    let i = (x as usize).min(samples.len() - 2);
    let frac = (x - i as f64).clamp(0.0, 1.0);
    (1.0 - frac) * samples[i] + frac * samples[i + 1]
}

/// Single-degree-of-freedom building under prescribed base acceleration.
///
/// Equation: m u_double_dot + c u_dot + k u = -m a_g(t), with
/// c = 2 zeta sqrt(k m) and u measured relative to the base, so the roof
/// displacement relative to the ground is u. The record is linearly
/// interpolated between samples and held at the last value at the final
/// instant. RK4 with four substeps per sample. Under constant a_g the
/// static solution is u = -a_g/omega^2 with omega = sqrt(k/m); the
/// terminal mean is the long-time check of that solution. One mode, no
/// soil, cracking, or P-delta effects: see [`crate::seismic`] for the
/// multi-storey model this toy mirrors.
pub fn earthquake_response(
    ground_accel_samples: &[f64],
    sample_dt_s: f64,
    mass_kg: f64,
    stiffness_n_per_m: f64,
    damping_ratio: f64,
) -> Result<EarthquakeResponseReport, ScenarioError> {
    if ground_accel_samples.len() < 2 {
        return Err(invalid(
            "ground_accel_samples needs at least two samples".to_string(),
        ));
    }
    if ground_accel_samples.iter().any(|a| !a.is_finite()) {
        return Err(invalid(
            "ground_accel_samples must all be finite".to_string(),
        ));
    }
    require_positive("sample_dt_s", sample_dt_s)?;
    require_positive("mass_kg", mass_kg)?;
    require_positive("stiffness_n_per_m", stiffness_n_per_m)?;
    require_nonnegative("damping_ratio", damping_ratio)?;

    fn deriv(
        state: [f64; 2],
        time: f64,
        samples: &[f64],
        sample_dt: f64,
        mass: f64,
        stiffness: f64,
        damping: f64,
    ) -> [f64; 2] {
        let accel = ground_acceleration(samples, sample_dt, time);
        [
            state[1],
            -(damping * state[1] + stiffness * state[0]) / mass - accel,
        ]
    }

    let damping = 2.0 * damping_ratio * (stiffness_n_per_m * mass_kg).sqrt();
    let omega = (stiffness_n_per_m / mass_kg).sqrt();
    let substeps_per_sample = 4usize;
    let h = sample_dt_s / substeps_per_sample as f64;
    let total_steps = (ground_accel_samples.len() - 1) * substeps_per_sample;
    let duration = (ground_accel_samples.len() - 1) as f64 * sample_dt_s;
    let mut state = [0.0_f64, 0.0];
    let mut peak_displacement = 0.0_f64;
    let mut peak_velocity = 0.0_f64;
    let mut terminal_sum = 0.0_f64;
    let mut terminal_count = 0usize;
    for step in 0..total_steps {
        let t = step as f64 * h;
        let deriv_at = |state: [f64; 2], time: f64| {
            deriv(
                state,
                time,
                ground_accel_samples,
                sample_dt_s,
                mass_kg,
                stiffness_n_per_m,
                damping,
            )
        };
        let k1 = deriv_at(state, t);
        let s2 = [state[0] + 0.5 * h * k1[0], state[1] + 0.5 * h * k1[1]];
        let k2 = deriv_at(s2, t + 0.5 * h);
        let s3 = [state[0] + 0.5 * h * k2[0], state[1] + 0.5 * h * k2[1]];
        let k3 = deriv_at(s3, t + 0.5 * h);
        let s4 = [state[0] + h * k3[0], state[1] + h * k3[1]];
        let k4 = deriv_at(s4, t + h);
        state[0] += h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
        state[1] += h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
        peak_displacement = peak_displacement.max(state[0].abs());
        peak_velocity = peak_velocity.max(state[1].abs());
        if t + h >= 0.5 * duration {
            terminal_sum += state[0];
            terminal_count += 1;
        }
    }
    let terminal_samples = &ground_accel_samples[ground_accel_samples.len() / 2..];
    let mean_accel = terminal_samples.iter().sum::<f64>() / terminal_samples.len() as f64;
    Ok(EarthquakeResponseReport {
        peak_displacement_m: peak_displacement,
        peak_velocity_m_per_s: peak_velocity,
        final_displacement_m: state[0],
        terminal_mean_displacement_m: terminal_sum / terminal_count.max(1) as f64,
        terminal_mean_ground_acceleration_m_per_s2: mean_accel,
        equilibrium_displacement_m: -mean_accel / (omega * omega),
        natural_frequency_rad_per_s: omega,
    })
}
/// Report for [`bridge_failure`]. Loads and capacities are forces in N.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeFailureReport {
    /// Time of the first path failure, if any, s.
    pub failure_time_s: Option<f64>,
    /// Time at which the last surviving path failed, if it did, s.
    pub collapse_time_s: Option<f64>,
    /// Index of the first failed path (0 or 1), if exactly one path
    /// failed first.
    pub failed_path: Option<usize>,
    /// Largest load demanded of the survivor path after shedding, N.
    pub survivor_peak_load_n: f64,
    /// Largest load ever carried by path 0, N.
    pub peak_load_path0_n: f64,
    /// Largest load ever carried by path 1, N.
    pub peak_load_path1_n: f64,
    /// Largest |carried_a + carried_b - applied| over steps before
    /// collapse, N. Zero by construction while a path survives.
    pub max_equilibrium_error_n: f64,
}

/// Two parallel load paths with degrading capacities and load shedding.
///
/// Both paths alive share the applied load equally. A path whose share
/// exceeds its current capacity fails and its share sheds to the
/// survivor, which then carries the full load and may itself fail, in
/// which case the bridge collapses at that sample time. Capacities
/// degrade linearly at `degradation_rate_n_per_s` (fatigue/corrosion
/// proxy) and are floored at zero. Equilibrium (shares sum to the
/// applied load) holds at every step before collapse by construction;
/// the report records the largest residual as the check. Geometry,
/// dynamics, and redistribution inertia are unresolved.
pub fn bridge_failure(
    loads_n: &[f64],
    sample_dt_s: f64,
    capacity_path0_n: f64,
    capacity_path1_n: f64,
    degradation_rate_n_per_s: f64,
) -> Result<BridgeFailureReport, ScenarioError> {
    if loads_n.is_empty() {
        return Err(invalid("loads_n must not be empty".to_string()));
    }
    if loads_n.iter().any(|load| !load.is_finite() || *load < 0.0) {
        return Err(invalid(
            "loads_n must be finite and nonnegative".to_string(),
        ));
    }
    require_positive("sample_dt_s", sample_dt_s)?;
    require_positive("capacity_path0_n", capacity_path0_n)?;
    require_positive("capacity_path1_n", capacity_path1_n)?;
    require_nonnegative("degradation_rate_n_per_s", degradation_rate_n_per_s)?;

    let mut alive = [true, true];
    let mut failure_time = None;
    let mut collapse_time = None;
    let mut failed_path = None;
    let mut survivor_peak_load = 0.0_f64;
    let mut peak_loads = [0.0_f64, 0.0_f64];
    let mut max_equilibrium_error = 0.0_f64;
    for (index, load) in loads_n.iter().enumerate() {
        let time = index as f64 * sample_dt_s;
        let capacities = [
            (capacity_path0_n - degradation_rate_n_per_s * time).max(0.0),
            (capacity_path1_n - degradation_rate_n_per_s * time).max(0.0),
        ];
        let mut carried = [0.0_f64, 0.0_f64];
        let mut collapsed_now = false;
        if alive[0] && alive[1] {
            let share = load / 2.0;
            let exceeds = [share > capacities[0], share > capacities[1]];
            if !exceeds[0] && !exceeds[1] {
                carried = [share, share];
            } else if exceeds[0] && exceeds[1] {
                failure_time = failure_time.or(Some(time));
                collapse_time = Some(time);
                alive = [false, false];
                collapsed_now = true;
                peak_loads[0] = peak_loads[0].max(share);
                peak_loads[1] = peak_loads[1].max(share);
            } else if exceeds[0] {
                alive[0] = false;
                failure_time = failure_time.or(Some(time));
                failed_path = failed_path.or(Some(0));
                carried = [0.0, *load];
                survivor_peak_load = survivor_peak_load.max(*load);
                peak_loads[1] = peak_loads[1].max(*load);
                if *load > capacities[1] {
                    collapse_time = Some(time);
                    alive[1] = false;
                    collapsed_now = true;
                }
            } else {
                alive[1] = false;
                failure_time = failure_time.or(Some(time));
                failed_path = failed_path.or(Some(1));
                carried = [*load, 0.0];
                survivor_peak_load = survivor_peak_load.max(*load);
                peak_loads[0] = peak_loads[0].max(*load);
                if *load > capacities[0] {
                    collapse_time = Some(time);
                    alive[0] = false;
                    collapsed_now = true;
                }
            }
        } else if alive[0] || alive[1] {
            let survivor = if alive[0] { 0 } else { 1 };
            carried[survivor] = *load;
            survivor_peak_load = survivor_peak_load.max(*load);
            peak_loads[survivor] = peak_loads[survivor].max(*load);
            if *load > capacities[survivor] {
                collapse_time = Some(time);
                alive[survivor] = false;
                collapsed_now = true;
            }
        } else {
            break;
        }
        if !collapsed_now {
            let error = (carried[0] + carried[1] - load).abs();
            max_equilibrium_error = max_equilibrium_error.max(error);
            peak_loads[0] = peak_loads[0].max(carried[0]);
            peak_loads[1] = peak_loads[1].max(carried[1]);
        }
        if collapsed_now {
            break;
        }
    }
    Ok(BridgeFailureReport {
        failure_time_s: failure_time,
        collapse_time_s: collapse_time,
        failed_path,
        survivor_peak_load_n: survivor_peak_load,
        peak_load_path0_n: peak_loads[0],
        peak_load_path1_n: peak_loads[1],
        max_equilibrium_error_n: max_equilibrium_error,
    })
}
/// Report for [`landslide`]. Stresses are in Pa and depths in m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandslideReport {
    /// Infinite-slope factor of safety, resisting over driving stress.
    pub factor_of_safety: f64,
    /// True when the factor of safety is below one.
    pub slides: bool,
    /// Pore pressure at the slip plane, rho_w g h_w cos^2(slope), Pa.
    pub pore_pressure_pa: f64,
    /// Driving shear stress gamma z sin(slope) cos(slope), Pa.
    pub driving_stress_pa: f64,
    /// Resisting stress c + effective normal stress tan(friction), Pa.
    pub resisting_stress_pa: f64,
    /// Water depth at which the factor of safety equals one, solved
    /// analytically. Zero when the dry slope already slides; `None`
    /// when friction is zero and water cannot change the balance.
    pub critical_water_depth_m: Option<f64>,
}

/// Infinite-slope stability with a water table raised by `water_depth_m`.
///
/// Angles are in radians. With unit weight gamma, soil depth z on the
/// slip plane, slope beta, cohesion c, friction angle phi, and vertical
/// water depth h_w above the slip plane, parallel-seepage pore pressure
/// is u = rho_w g h_w cos^2(beta), and
/// FS = (c + (gamma z cos^2(beta) - u) tan(phi))
///      / (gamma z sin(beta) cos(beta)).
/// The effective normal stress is floored at zero (the soil cannot pull
/// on the slip plane), which caps the pore pressure contribution once
/// the water depth exceeds the soil depth. Setting FS = 1 gives the
/// analytic critical water depth in the report. No transient seepage,
/// roots, or three-dimensional end effects.
pub fn landslide(
    water_depth_m: f64,
    slope_angle_rad: f64,
    cohesion_pa: f64,
    friction_angle_rad: f64,
    unit_weight_n_per_m3: f64,
    soil_depth_m: f64,
) -> Result<LandslideReport, ScenarioError> {
    require_nonnegative("water_depth_m", water_depth_m)?;
    require_finite("slope_angle_rad", slope_angle_rad)?;
    require_finite("friction_angle_rad", friction_angle_rad)?;
    if slope_angle_rad <= 0.0 || slope_angle_rad >= PI / 2.0 {
        return Err(invalid(
            "slope_angle_rad must lie between zero and pi/2".to_string(),
        ));
    }
    if !(0.0..PI / 2.0).contains(&friction_angle_rad) {
        return Err(invalid(
            "friction_angle_rad must lie between zero and pi/2".to_string(),
        ));
    }
    require_nonnegative("cohesion_pa", cohesion_pa)?;
    require_positive("unit_weight_n_per_m3", unit_weight_n_per_m3)?;
    require_positive("soil_depth_m", soil_depth_m)?;

    let cos_slope = slope_angle_rad.cos();
    let sin_slope = slope_angle_rad.sin();
    let tan_friction = friction_angle_rad.tan();
    let gamma_z = unit_weight_n_per_m3 * soil_depth_m;
    let pore_pressure = WATER_DENSITY * GRAVITY * water_depth_m * cos_slope * cos_slope;
    let normal_stress = gamma_z * cos_slope * cos_slope;
    let effective_normal = (normal_stress - pore_pressure).max(0.0);
    let driving = gamma_z * sin_slope * cos_slope;
    let resisting = cohesion_pa + effective_normal * tan_friction;
    let numerator = cohesion_pa + normal_stress * tan_friction - driving;
    let critical_water_depth = if numerator <= 0.0 {
        Some(0.0)
    } else if tan_friction <= 0.0 {
        None
    } else {
        Some(numerator / (tan_friction * WATER_DENSITY * GRAVITY * cos_slope * cos_slope))
    };
    Ok(LandslideReport {
        factor_of_safety: resisting / driving,
        slides: resisting < driving,
        pore_pressure_pa: pore_pressure,
        driving_stress_pa: driving,
        resisting_stress_pa: resisting,
        critical_water_depth_m: critical_water_depth,
    })
}

/// Report for [`aircraft_flight`]. Positions are along-track metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AircraftFlightReport {
    /// Ground-track position at the end of the run, m.
    pub final_position_m: f64,
    /// Total displacement including wind, m.
    pub displacement_m: f64,
    /// Displacement with the gust removed, m.
    pub no_gust_displacement_m: f64,
    /// Displacement caused by the gust alone (actual minus no-gust), m.
    /// For gust A sin(2 pi t / T) starting at zero phase this tends to
    /// A T / (2 pi) (1 - cos(2 pi t / T)).
    pub gust_displacement_m: f64,
    /// Largest gust displacement magnitude seen during the run, m.
    pub peak_abs_gust_displacement_m: f64,
}

/// Point-mass along-track flight through a sinusoidal gust.
///
/// The aircraft holds a constant air-relative along-track speed and the
/// ground velocity is that speed plus the wind: baseline wind plus
/// gust_amplitude sin(2 pi t / gust_period). Position is integrated by
/// RK4 with the caller step (subdivided to divide the duration evenly).
/// The gust contribution is reported against the analytic integral of
/// the gust, checked in the tests. Heading, lift, drag, and attitude
/// dynamics are unresolved; see [`crate::landscape`] for the fuller
/// point-mass aircraft this mirrors.
pub fn aircraft_flight(
    duration_s: f64,
    airspeed_m_per_s: f64,
    baseline_wind_m_per_s: f64,
    gust_amplitude_m_per_s: f64,
    gust_period_s: f64,
    step_s: f64,
) -> Result<AircraftFlightReport, ScenarioError> {
    require_positive("duration_s", duration_s)?;
    require_nonnegative("airspeed_m_per_s", airspeed_m_per_s)?;
    require_finite("baseline_wind_m_per_s", baseline_wind_m_per_s)?;
    require_finite("gust_amplitude_m_per_s", gust_amplitude_m_per_s)?;
    require_positive("gust_period_s", gust_period_s)?;
    require_positive("step_s", step_s)?;

    fn ground_velocity(
        time: f64,
        airspeed: f64,
        baseline_wind: f64,
        gust_amplitude: f64,
        gust_period: f64,
    ) -> f64 {
        airspeed + baseline_wind + gust_amplitude * (TAU * time / gust_period).sin()
    }

    let steps = (duration_s / step_s).ceil() as usize;
    if steps == 0 || steps > 5_000_000 {
        return Err(invalid(
            "step_s must divide duration_s into at most 5000000 steps".to_string(),
        ));
    }
    let dt = duration_s / steps as f64;
    let cruise = airspeed_m_per_s + baseline_wind_m_per_s;
    let mut position = 0.0_f64;
    let mut peak_gust_displacement = 0.0_f64;
    for step in 0..steps {
        let t = step as f64 * dt;
        let velocity = |time: f64| {
            ground_velocity(
                time,
                airspeed_m_per_s,
                baseline_wind_m_per_s,
                gust_amplitude_m_per_s,
                gust_period_s,
            )
        };
        let k1 = velocity(t);
        let k2 = velocity(t + 0.5 * dt);
        let k3 = k2;
        let k4 = velocity(t + dt);
        position += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let elapsed = (step + 1) as f64 * dt;
        peak_gust_displacement = peak_gust_displacement.max((position - cruise * elapsed).abs());
    }
    let no_gust_displacement = cruise * duration_s;
    Ok(AircraftFlightReport {
        final_position_m: position,
        displacement_m: position,
        no_gust_displacement_m: no_gust_displacement,
        gust_displacement_m: position - no_gust_displacement,
        peak_abs_gust_displacement_m: peak_gust_displacement,
    })
}
/// Report for [`ocean_ecosystem`]. Totals are density integrated over
/// the column (density times length); rates are per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanEcosystemReport {
    /// Initial integrated density, dx times the sum over cells.
    pub initial_total: f64,
    /// Final integrated density, dx times the sum over cells.
    pub final_total: f64,
    /// Cumulative integrated growth (source) over the run.
    pub cumulative_growth: f64,
    /// Cumulative net boundary inflow (left advective inflow minus
    /// right advective outflow; diffusion is zero-flux at both faces).
    pub cumulative_boundary_net_flux: f64,
    /// Balance residual: final minus initial total minus (growth plus
    /// boundary net flux). Zero up to rounding because RK4 preserves
    /// this linear invariant.
    pub conservation_error: f64,
    /// Largest cell density seen at step ends.
    pub peak_density: f64,
    /// Mean final cell density.
    pub final_mean_density: f64,
    /// Largest (warmest-cell) linear growth coefficient, 1/s.
    pub warmest_growth_rate_per_s: f64,
    /// Smallest (coldest-cell) linear growth coefficient, 1/s.
    pub coldest_growth_rate_per_s: f64,
}

#[allow(clippy::too_many_arguments)]
fn ocean_deriv(
    state: &[f64],
    dx: f64,
    current: f64,
    diffusion: f64,
    growth_rates: &[f64],
    carrying_density: f64,
    inflow_density: f64,
) -> (Vec<f64>, f64, f64) {
    let cells = state.len();
    let mut fluxes = vec![0.0_f64; cells + 1];
    fluxes[0] = current * inflow_density;
    for i in 0..cells - 1 {
        fluxes[i + 1] = current * state[i] - diffusion * (state[i + 1] - state[i]) / dx;
    }
    fluxes[cells] = current * state[cells - 1];
    let mut deriv = vec![0.0_f64; cells];
    let mut growth_rate = 0.0_f64;
    for i in 0..cells {
        // The carrying capacity slows growth. A negative rate is mortality and
        // does not depend on it: in the logistic form it would change sign
        // above the capacity and make the population explode.
        let rate = growth_rates[i];
        let crowding = if rate > 0.0 {
            1.0 - state[i] / carrying_density
        } else {
            1.0
        };
        let source = rate * state[i] * crowding;
        growth_rate += dx * source;
        deriv[i] = -(fluxes[i + 1] - fluxes[i]) / dx + source;
    }
    let boundary_rate = fluxes[0] - fluxes[cells];
    (deriv, boundary_rate, growth_rate)
}

/// Prescribed temperature profile and derived growth field for
/// [`ocean_ecosystem`], expressed as a coupling [`Participant`].
///
/// The temperature proxy is externally prescribed and constant
/// in time, so this participant's state (the per-cell temperature
/// profile) does not evolve: `step` recomputes nothing and offers
/// the growth coefficients `growth_coefficient * T_i` under
/// [`OCEAN_GROWTH_FIELD`] every round. Because the offered field
/// is the same in every round, the Jacobi freezing of exchange
/// fields per round does not change the water column's numerics
/// relative to the direct implementation, whose growth rates are
/// likewise time-independent (see the deviation test).
struct EcosystemParticipant {
    temperatures_c: Vec<f64>,
    growth_coefficient: f64,
    growth_rates: Vec<f64>,
    stable_dt_value: f64,
}

impl EcosystemParticipant {
    fn new(temperatures_c: Vec<f64>, growth_coefficient: f64, stable_dt: f64) -> Self {
        let growth_rates = temperatures_c
            .iter()
            .map(|temperature| growth_coefficient * temperature)
            .collect();
        Self {
            temperatures_c,
            growth_coefficient,
            growth_rates,
            stable_dt_value: stable_dt,
        }
    }
}

impl Participant for EcosystemParticipant {
    fn id(&self) -> &str {
        "ecosystem"
    }

    fn stable_dt(&self) -> f64 {
        self.stable_dt_value
    }

    fn step(
        &mut self,
        dt: f64,
        _exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant ecosystem step dt must be positive and finite, got {dt}"
            )));
        }
        Ok(vec![(
            OCEAN_GROWTH_FIELD.to_string(),
            self.growth_rates.clone(),
        )])
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        vec![(
            "ecosystem.temperature_c".to_string(),
            self.temperatures_c.clone(),
        )]
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        let temperatures = vector_checkpoint_field(
            fields,
            "ecosystem.temperature_c",
            "ecosystem",
            self.temperatures_c.len(),
        )?;
        self.growth_rates = temperatures
            .iter()
            .map(|temperature| self.growth_coefficient * temperature)
            .collect();
        self.temperatures_c = temperatures;
        Ok(())
    }
}

/// Advection-diffusion-reaction water column for
/// [`ocean_ecosystem`], expressed as a coupling [`Participant`].
///
/// `step` is one RK4 step of the direct implementation, moved
/// verbatim, except that the growth coefficients come from the
/// exchanged [`OCEAN_GROWTH_FIELD`] when present. The first round
/// of a `run_exchange` call passes an empty exchange slice, so
/// the construction seed (the same static growth vector the
/// ecosystem participant derives from its temperature profile)
/// is used there, mirroring the seed pattern of
/// `GridExchangeParticipant`. Cumulative growth and boundary
/// flux integrals and the peak density are checkpointed state,
/// so rollback restores them with the density field.
struct WaterColumnParticipant {
    dx_m: f64,
    current_m_per_s: f64,
    diffusion_m2_per_s: f64,
    carrying_density: f64,
    inflow_density: f64,
    seed_growth_rates: Vec<f64>,
    state: Vec<f64>,
    cumulative_growth: f64,
    cumulative_boundary: f64,
    peak_density: f64,
    stable_dt_value: f64,
}

impl WaterColumnParticipant {
    #[allow(clippy::too_many_arguments)]
    fn new(
        dx_m: f64,
        current_m_per_s: f64,
        diffusion_m2_per_s: f64,
        carrying_density: f64,
        inflow_density: f64,
        initial_density: f64,
        seed_growth_rates: Vec<f64>,
        stable_dt: f64,
    ) -> Self {
        Self {
            dx_m,
            current_m_per_s,
            diffusion_m2_per_s,
            carrying_density,
            inflow_density,
            state: vec![initial_density; seed_growth_rates.len()],
            seed_growth_rates,
            cumulative_growth: 0.0,
            cumulative_boundary: 0.0,
            peak_density: initial_density,
            stable_dt_value: stable_dt,
        }
    }

    fn state(&self) -> &[f64] {
        &self.state
    }

    fn cumulative_growth(&self) -> f64 {
        self.cumulative_growth
    }

    fn cumulative_boundary_net_flux(&self) -> f64 {
        self.cumulative_boundary
    }

    fn peak_density(&self) -> f64 {
        self.peak_density
    }
}

impl Participant for WaterColumnParticipant {
    fn id(&self) -> &str {
        "water_column"
    }

    fn stable_dt(&self) -> f64 {
        self.stable_dt_value
    }

    fn step(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant water_column step dt must be positive and finite, got {dt}"
            )));
        }
        let exchanged = exchange
            .iter()
            .find(|(name, _)| name == OCEAN_GROWTH_FIELD)
            .map(|(_, values)| values.clone());
        if let Some(values) = &exchanged {
            if values.len() != self.state.len() {
                return Err(CouplingError::DimensionMismatch(format!(
                    "participant water_column got {} growth rates for {} cells",
                    values.len(),
                    self.state.len()
                )));
            }
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant water_column growth rates have a non-finite value at index {index}"
                )));
            }
        }
        let growth_rates: &[f64] = exchanged.as_deref().unwrap_or(&self.seed_growth_rates);
        let (k1, b1, g1) = ocean_deriv(
            &self.state,
            self.dx_m,
            self.current_m_per_s,
            self.diffusion_m2_per_s,
            growth_rates,
            self.carrying_density,
            self.inflow_density,
        );
        let stage2: Vec<f64> = self
            .state
            .iter()
            .zip(&k1)
            .map(|(n, k)| n + 0.5 * dt * k)
            .collect();
        let (k2, b2, g2) = ocean_deriv(
            &stage2,
            self.dx_m,
            self.current_m_per_s,
            self.diffusion_m2_per_s,
            growth_rates,
            self.carrying_density,
            self.inflow_density,
        );
        let stage3: Vec<f64> = self
            .state
            .iter()
            .zip(&k2)
            .map(|(n, k)| n + 0.5 * dt * k)
            .collect();
        let (k3, b3, g3) = ocean_deriv(
            &stage3,
            self.dx_m,
            self.current_m_per_s,
            self.diffusion_m2_per_s,
            growth_rates,
            self.carrying_density,
            self.inflow_density,
        );
        let stage4: Vec<f64> = self
            .state
            .iter()
            .zip(&k3)
            .map(|(n, k)| n + dt * k)
            .collect();
        let (k4, b4, g4) = ocean_deriv(
            &stage4,
            self.dx_m,
            self.current_m_per_s,
            self.diffusion_m2_per_s,
            growth_rates,
            self.carrying_density,
            self.inflow_density,
        );
        for ((((n, a), b), c), d) in self
            .state
            .iter_mut()
            .zip(k1.iter())
            .zip(k2.iter())
            .zip(k3.iter())
            .zip(k4.iter())
        {
            *n += dt / 6.0 * (a + 2.0 * b + 2.0 * c + d);
        }
        self.cumulative_boundary += dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        self.cumulative_growth += dt / 6.0 * (g1 + 2.0 * g2 + 2.0 * g3 + g4);
        if self.state.iter().any(|n| !n.is_finite()) {
            return Err(CouplingError::ExchangeFailed(
                "participant water_column produced a non-finite density".to_string(),
            ));
        }
        for n in &self.state {
            self.peak_density = self.peak_density.max(*n);
        }
        Ok(vec![])
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        vec![
            ("water_column.density".to_string(), self.state.clone()),
            (
                "water_column.cumulative_growth".to_string(),
                vec![self.cumulative_growth],
            ),
            (
                "water_column.cumulative_boundary_net_flux".to_string(),
                vec![self.cumulative_boundary],
            ),
            (
                "water_column.peak_density".to_string(),
                vec![self.peak_density],
            ),
        ]
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        let state = vector_checkpoint_field(
            fields,
            "water_column.density",
            "water_column",
            self.state.len(),
        )?;
        let cumulative_growth =
            scalar_checkpoint_field(fields, "water_column.cumulative_growth", "water_column")?;
        let cumulative_boundary = scalar_checkpoint_field(
            fields,
            "water_column.cumulative_boundary_net_flux",
            "water_column",
        )?;
        let peak_density =
            scalar_checkpoint_field(fields, "water_column.peak_density", "water_column")?;
        self.state = state;
        self.cumulative_growth = cumulative_growth;
        self.cumulative_boundary = cumulative_boundary;
        self.peak_density = peak_density;
        Ok(())
    }
}

/// One-dimensional advection-diffusion-reaction column for fish density.
///
/// Cells run from the surface (index 0) downward with spacing `dx` m;
/// cell i sits at proxy depth (i + 0.5) dx. The prescribed current
/// moves toward increasing index (downstream). Temperature is the
/// scalar proxy T_i = surface_temperature - gradient times depth, in
/// degrees C, and the local growth coefficient is the linear proxy
/// r_i = growth_coefficient times T_i, with logistic saturation at
/// `carrying_density`. Below 0 degrees C the coefficient is negative and
/// acts as plain mortality, r_i N, without the saturation. The semi-discrete finite-volume system (upwind
/// advection, centred diffusion, zero diffusive flux at the faces,
/// prescribed inflow density at the left face) is integrated by RK4
/// with a stability-limited step. Cumulative growth and boundary flux
/// integrals are integrated alongside, so mass balance closes to
/// rounding. One column and one species proxy only; behaviour, food
/// webs, and back-reaction on the flow are unresolved.
///
/// Execution goes through the coupling graph: one exchange round
/// per internal RK4 step between [`EcosystemParticipant`]
/// (owner of the prescribed temperature profile; offers the
/// growth field) and [`WaterColumnParticipant`] (transport plus
/// reaction, consuming the growth field frozen at the previous
/// round). The growth field is time-independent, so Jacobi
/// freezing does not change the reaction term relative to the
/// direct same-stage evaluation and the report numbers are
/// unchanged; see `ocean_migration_matches_pre_migration_numbers`
/// in the tests for the measured deviation.
#[allow(clippy::too_many_arguments)]
pub fn ocean_ecosystem(
    cells: usize,
    dx_m: f64,
    duration_s: f64,
    current_m_per_s: f64,
    diffusion_m2_per_s: f64,
    growth_coefficient: f64,
    carrying_density: f64,
    initial_density: f64,
    inflow_density: f64,
    surface_temperature_c: f64,
    temperature_gradient_c_per_m: f64,
) -> Result<OceanEcosystemReport, ScenarioError> {
    if cells < 2 {
        return Err(invalid("cells must be at least 2".to_string()));
    }
    require_positive("dx_m", dx_m)?;
    require_positive("duration_s", duration_s)?;
    require_nonnegative("current_m_per_s", current_m_per_s)?;
    require_nonnegative("diffusion_m2_per_s", diffusion_m2_per_s)?;
    require_nonnegative("growth_coefficient", growth_coefficient)?;
    require_positive("carrying_density", carrying_density)?;
    require_nonnegative("initial_density", initial_density)?;
    require_nonnegative("inflow_density", inflow_density)?;
    require_finite("surface_temperature_c", surface_temperature_c)?;
    require_finite("temperature_gradient_c_per_m", temperature_gradient_c_per_m)?;

    let temperatures: Vec<f64> = (0..cells)
        .map(|i| {
            let depth = (i as f64 + 0.5) * dx_m;
            surface_temperature_c - temperature_gradient_c_per_m * depth
        })
        .collect();
    let growth_rates: Vec<f64> = temperatures
        .iter()
        .map(|temperature| growth_coefficient * temperature)
        .collect();
    let warmest = growth_rates
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let coldest = growth_rates.iter().copied().fold(f64::INFINITY, f64::min);

    let mut dt_stable = duration_s / 200.0;
    if current_m_per_s > 0.0 {
        dt_stable = dt_stable.min(0.4 * dx_m / current_m_per_s);
    }
    if diffusion_m2_per_s > 0.0 {
        dt_stable = dt_stable.min(0.4 * dx_m * dx_m / (2.0 * diffusion_m2_per_s));
    }
    let max_rate = growth_rates.iter().map(|r| r.abs()).fold(0.0_f64, f64::max);
    if max_rate > 0.0 {
        dt_stable = dt_stable.min(0.2 / max_rate);
    }
    let steps = (duration_s / dt_stable).ceil() as usize;
    if steps == 0 || steps > 1_000_000 {
        return Err(invalid(
            "ocean_ecosystem requires more than 1000000 stable steps".to_string(),
        ));
    }
    let dt = duration_s / steps as f64;

    let mut ecosystem = EcosystemParticipant::new(temperatures, growth_coefficient, dt);
    let mut water = WaterColumnParticipant::new(
        dx_m,
        current_m_per_s,
        diffusion_m2_per_s,
        carrying_density,
        inflow_density,
        initial_density,
        growth_rates.clone(),
        dt,
    );
    let initial_total = dx_m * water.state().iter().sum::<f64>();
    let mut participants: [&mut dyn Participant; 2] = [&mut ecosystem, &mut water];
    run_exchange(
        &mut participants,
        dt,
        steps,
        &[OCEAN_GROWTH_FIELD.to_string()],
    )
    .map_err(|error| invalid(format!("ocean coupling exchange failed: {error}")))?;
    let final_total = dx_m * water.state().iter().sum::<f64>();
    Ok(OceanEcosystemReport {
        initial_total,
        final_total,
        cumulative_growth: water.cumulative_growth(),
        cumulative_boundary_net_flux: water.cumulative_boundary_net_flux(),
        conservation_error: (final_total - initial_total)
            - (water.cumulative_growth() + water.cumulative_boundary_net_flux()),
        peak_density: water.peak_density(),
        final_mean_density: water.state().iter().sum::<f64>() / cells as f64,
        warmest_growth_rate_per_s: warmest,
        coldest_growth_rate_per_s: coldest,
    })
}
/// Report for [`planetary_environment`]. Temperatures are in K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetaryEnvironmentReport {
    /// Box temperature at the end of the run, K.
    pub final_temperature_k: f64,
    /// Mean box temperature over the last orbit (or the whole run when
    /// shorter than one orbit), K.
    pub mean_temperature_last_period_k: f64,
    /// Time mean of the equilibrium temperature over one full orbit,
    /// including distance variation and eclipses, K.
    pub equilibrium_mean_temperature_k: f64,
    /// Smallest box temperature sampled, K.
    pub min_temperature_k: f64,
    /// Largest box temperature sampled, K.
    pub max_temperature_k: f64,
    /// Mean orbital radius over the last orbit, m.
    pub mean_orbit_radius_m: f64,
    /// Elapsed time in orbital periods.
    pub elapsed_periods: f64,
}

/// Orbit-phase sampling of a Keplerian ellipse heating one atmosphere
/// box toward equilibrium.
///
/// The orbital phase theta = 2 pi t / period gives radius
/// r = a (1 - e^2) / (1 + e cos theta) and stellar flux
/// F = F_a (a/r)^2 relative to the value F_a at the semi-major axis a,
/// except inside an eclipse of half-angle 0.10 rad about superior
/// conjunction (theta = pi), where the flux is zero. The equilibrium
/// temperature scales as the fourth root of flux,
/// T_eq = T_a (F/F_a)^(1/4), and the box obeys Newtonian relaxation
/// dT/dt = (T_eq(t) - T) / tau. Over integer orbits in the periodic
/// regime the mean temperature equals the mean equilibrium temperature,
/// which is the long-run check. Uniform-in-phase sampling of an ellipse
/// is a stated simplification (true Kepler motion would dwell longer
/// near apoapsis); no seasons, albedo feedback, or vertical structure.
#[allow(clippy::too_many_arguments)]
pub fn planetary_environment(
    semi_major_axis_m: f64,
    orbital_period_s: f64,
    eccentricity: f64,
    stellar_flux_at_axis_w_per_m2: f64,
    equilibrium_temperature_at_axis_k: f64,
    thermal_time_constant_s: f64,
    duration_s: f64,
    initial_temperature_k: f64,
) -> Result<PlanetaryEnvironmentReport, ScenarioError> {
    require_positive("semi_major_axis_m", semi_major_axis_m)?;
    require_positive("orbital_period_s", orbital_period_s)?;
    require_finite("eccentricity", eccentricity)?;
    if !(0.0..0.95).contains(&eccentricity) {
        return Err(invalid(
            "eccentricity must lie between 0 and 0.95".to_string(),
        ));
    }
    require_positive(
        "stellar_flux_at_axis_w_per_m2",
        stellar_flux_at_axis_w_per_m2,
    )?;
    require_positive(
        "equilibrium_temperature_at_axis_k",
        equilibrium_temperature_at_axis_k,
    )?;
    require_positive("thermal_time_constant_s", thermal_time_constant_s)?;
    require_positive("duration_s", duration_s)?;
    require_positive("initial_temperature_k", initial_temperature_k)?;

    let radius_at = |theta: f64| -> f64 {
        semi_major_axis_m * (1.0 - eccentricity * eccentricity) / (1.0 + eccentricity * theta.cos())
    };
    let equilibrium_at = |theta: f64| -> f64 {
        if (theta - PI).abs() < ECLIPSE_HALF_ANGLE_RAD {
            return 0.0;
        }
        let radius_factor = radius_at(theta) / semi_major_axis_m;
        equilibrium_temperature_at_axis_k * (1.0 / (radius_factor * radius_factor)).powf(0.25)
    };

    let mean_samples = 8192usize;
    let mut equilibrium_sum = 0.0_f64;
    for i in 0..mean_samples {
        let theta = (i as f64 + 0.5) / mean_samples as f64 * TAU;
        equilibrium_sum += equilibrium_at(theta);
    }
    let equilibrium_mean = equilibrium_sum / mean_samples as f64;

    let dt_target = (orbital_period_s / 2000.0).min(thermal_time_constant_s / 20.0);
    let steps = (duration_s / dt_target).ceil() as usize;
    if steps == 0 || steps > 2_000_000 {
        return Err(invalid(
            "planetary_environment requires too many steps".to_string(),
        ));
    }
    let dt = duration_s / steps as f64;
    let phase_at = |time: f64| -> f64 { (TAU * time / orbital_period_s) % TAU };
    let equilibrium_of_time = |time: f64| equilibrium_at(phase_at(time));
    let deriv = |time: f64, temperature: f64| -> f64 {
        (equilibrium_of_time(time) - temperature) / thermal_time_constant_s
    };

    let mut temperature = initial_temperature_k;
    let mut temperatures = Vec::with_capacity(steps + 1);
    let mut radii = Vec::with_capacity(steps + 1);
    temperatures.push(temperature);
    radii.push(radius_at(phase_at(0.0)));
    let mut min_temperature = temperature;
    let mut max_temperature = temperature;
    for step in 0..steps {
        let t = step as f64 * dt;
        let k1 = deriv(t, temperature);
        let k2 = deriv(t + 0.5 * dt, temperature + 0.5 * dt * k1);
        let k3 = deriv(t + 0.5 * dt, temperature + 0.5 * dt * k2);
        let k4 = deriv(t + dt, temperature + dt * k3);
        temperature += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        min_temperature = min_temperature.min(temperature);
        max_temperature = max_temperature.max(temperature);
        temperatures.push(temperature);
        radii.push(radius_at(phase_at(t + dt)));
    }

    let window_start = duration_s - orbital_period_s.min(duration_s);
    let mut temperature_integral = 0.0_f64;
    let mut radius_integral = 0.0_f64;
    let mut window_time = 0.0_f64;
    for i in 0..steps {
        let mid_time = (i as f64 + 0.5) * dt;
        if mid_time >= window_start {
            temperature_integral += 0.5 * (temperatures[i] + temperatures[i + 1]) * dt;
            radius_integral += 0.5 * (radii[i] + radii[i + 1]) * dt;
            window_time += dt;
        }
    }
    let window = if window_time > 0.0 { window_time } else { dt };
    Ok(PlanetaryEnvironmentReport {
        final_temperature_k: temperature,
        mean_temperature_last_period_k: temperature_integral / window,
        equilibrium_mean_temperature_k: equilibrium_mean,
        min_temperature_k: min_temperature,
        max_temperature_k: max_temperature,
        mean_orbit_radius_m: radius_integral / window,
        elapsed_periods: duration_s / orbital_period_s,
    })
}
/// Report for [`wildfire`]. Fuel quantities are kg over the whole grid
/// unless named as a cell count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WildfireReport {
    /// Cells fully burned, cells.
    pub burned_cells: usize,
    /// Cells still burning at the end, cells.
    pub burning_cells: usize,
    /// Cells never ignited, cells.
    pub unburned_cells: usize,
    /// Burned cells divided by total cells.
    pub burned_fraction: f64,
    /// Fuel present before ignition, kg.
    pub initial_fuel_kg: f64,
    /// Fuel consumed (burned-out cells plus partial burning cells), kg.
    pub consumed_fuel_kg: f64,
    /// Fuel remaining in never-ignited cells, kg.
    pub unburned_fuel_kg: f64,
    /// Fuel remaining in burning cells, kg.
    pub burning_fuel_kg: f64,
    /// Cumulative heat proxy, consumed fuel times heat per unit fuel.
    pub total_heat_released: f64,
    /// Balance residual: initial minus (consumed plus unburned plus
    /// burning). Zero up to rounding.
    pub conservation_error_kg: f64,
}

/// Deterministic cellular wildfire on a uniform fuel grid.
///
/// Cells start with `fuel_load_kg_per_cell` and the centre cell ignites
/// at t = 0. Each step (length `dt_s`), neighbours of cells burning at
/// the step start ignite when the fuel moisture fraction is at or below
/// a threshold: the base `moisture_threshold` for upwind and crosswind
/// neighbours, and threshold + 0.02 per (m/s) of wind speed for the
/// downwind (east, +x) neighbour. Above the applicable threshold a cell
/// is immune, so with zero wind moisture over the base threshold stops
/// all spread. A burning cell consumes its fuel linearly over
/// `burn_duration_s`, then is burned; newly ignited cells start
/// consuming on the following step. Heat is a proxy: consumed fuel
/// times `heat_per_fuel`. Four-neighbour spread, one wind direction,
/// and uniform fuel and moisture throughout; no spotting, suppression,
/// or terrain.
#[allow(clippy::too_many_arguments)]
pub fn wildfire(
    width: usize,
    height: usize,
    fuel_load_kg_per_cell: f64,
    moisture_fraction: f64,
    moisture_threshold: f64,
    wind_speed_m_per_s: f64,
    burn_duration_s: f64,
    dt_s: f64,
    duration_s: f64,
    heat_per_fuel: f64,
) -> Result<WildfireReport, ScenarioError> {
    if width == 0 || height == 0 {
        return Err(invalid("width and height must be positive".to_string()));
    }
    require_positive("fuel_load_kg_per_cell", fuel_load_kg_per_cell)?;
    require_nonnegative("moisture_fraction", moisture_fraction)?;
    require_nonnegative("moisture_threshold", moisture_threshold)?;
    require_nonnegative("wind_speed_m_per_s", wind_speed_m_per_s)?;
    require_positive("burn_duration_s", burn_duration_s)?;
    require_positive("dt_s", dt_s)?;
    require_nonnegative("duration_s", duration_s)?;
    require_nonnegative("heat_per_fuel", heat_per_fuel)?;

    const UNBURNED: u8 = 0;
    const BURNING: u8 = 1;
    const BURNED: u8 = 2;
    let cells = width * height;
    let mut state = vec![UNBURNED; cells];
    let mut remaining = vec![fuel_load_kg_per_cell; cells];
    let mut burn_age = vec![0usize; cells];
    let centre = (height / 2) * width + width / 2;
    state[centre] = BURNING;
    let burn_steps = ((burn_duration_s / dt_s).ceil() as usize).max(1);
    let per_step = fuel_load_kg_per_cell / burn_steps as f64;
    let steps = (duration_s / dt_s).ceil() as usize;
    let downwind_threshold =
        moisture_threshold + DOWNWIND_MOISTURE_BONUS_PER_SPEED * wind_speed_m_per_s;
    let mut consumed_fuel = 0.0_f64;
    let mut heat_released = 0.0_f64;
    for _ in 0..steps {
        let burning_snapshot: Vec<bool> = state.iter().map(|s| *s == BURNING).collect();
        let mut ignitions: Vec<usize> = Vec::new();
        for (index, was_burning) in burning_snapshot.iter().enumerate() {
            if !was_burning {
                continue;
            }
            let x = index % width;
            let y = index / width;
            let east = if x + 1 < width { Some(index + 1) } else { None };
            let west = if x > 0 { Some(index - 1) } else { None };
            let south = if y > 0 { Some(index - width) } else { None };
            let north = if y + 1 < height {
                Some(index + width)
            } else {
                None
            };
            let neighbours: [(Option<usize>, bool); 4] =
                [(east, true), (west, false), (south, false), (north, false)];
            for (target, is_downwind) in neighbours {
                if let Some(target) = target {
                    let threshold = if is_downwind {
                        downwind_threshold
                    } else {
                        moisture_threshold
                    };
                    if state[target] == UNBURNED
                        && remaining[target] > 0.0
                        && moisture_fraction <= threshold
                    {
                        ignitions.push(target);
                    }
                }
            }
        }
        for target in ignitions {
            if state[target] == UNBURNED {
                state[target] = BURNING;
                burn_age[target] = 0;
            }
        }
        for (index, was_burning) in burning_snapshot.iter().enumerate() {
            if !was_burning {
                continue;
            }
            burn_age[index] += 1;
            let consumed = if burn_age[index] >= burn_steps {
                let rest = remaining[index];
                remaining[index] = 0.0;
                state[index] = BURNED;
                rest
            } else {
                let amount = per_step.min(remaining[index]);
                remaining[index] -= amount;
                amount
            };
            consumed_fuel += consumed;
            heat_released += consumed * heat_per_fuel;
        }
    }

    let mut burned_cells = 0usize;
    let mut burning_cells = 0usize;
    let mut unburned_cells = 0usize;
    let mut unburned_fuel = 0.0_f64;
    let mut burning_fuel = 0.0_f64;
    for index in 0..cells {
        match state[index] {
            BURNING => {
                burning_cells += 1;
                burning_fuel += remaining[index];
            }
            BURNED => burned_cells += 1,
            _ => {
                unburned_cells += 1;
                unburned_fuel += remaining[index];
            }
        }
    }
    let initial_fuel = fuel_load_kg_per_cell * cells as f64;
    Ok(WildfireReport {
        burned_cells,
        burning_cells,
        unburned_cells,
        burned_fraction: burned_cells as f64 / cells as f64,
        initial_fuel_kg: initial_fuel,
        consumed_fuel_kg: consumed_fuel,
        unburned_fuel_kg: unburned_fuel,
        burning_fuel_kg: burning_fuel,
        total_heat_released: heat_released,
        conservation_error_kg: initial_fuel - (consumed_fuel + unburned_fuel + burning_fuel),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
        (actual - expected).abs() <= tolerance
    }

    #[test]
    fn coastal_depth_integrates_rain_minus_losses_and_loads_wall() {
        let report = coastal_flooding(0.01, 100.0, 0.002, 0.01, 10.0, 0.0).unwrap();
        let equilibrium_depth = (0.01 - 0.002) / 0.01;
        let analytic_final = equilibrium_depth * (1.0 - (-0.01_f64 * 100.0).exp());
        assert!(close(report.final_depth_m, analytic_final, 1e-6));
        assert!(close(report.peak_depth_m, analytic_final, 1e-6));
        assert!(report.conservation_error_m.abs() < 1e-9);
        let expected_force = 0.5 * WATER_DENSITY * GRAVITY * analytic_final.powi(2) * 10.0;
        assert!(close(report.peak_force_n, expected_force, 1e-3));
        assert!(close(report.total_rainfall_depth_m, 1.0, 1e-12));
        let dry_report = coastal_flooding(0.001, 50.0, 0.01, 0.05, 2.0, 0.0).unwrap();
        assert_eq!(dry_report.final_depth_m, 0.0);
        assert!(dry_report.conservation_error_m.abs() < 1e-9);
    }

    #[test]
    fn coastal_migration_matches_pre_migration_numbers() {
        // Reports recorded from the direct implementation before
        // the coupling-graph migration, for the analytic case
        // above and a case with nonzero initial depth. The
        // migrated execution (one exchange round per internal
        // RK4 step, rain participant offering the depth field,
        // structure participant recording peaks from it) must
        // reproduce them bit for bit.
        let report = coastal_flooding(0.01, 100.0, 0.002, 0.01, 10.0, 0.0).unwrap();
        assert_eq!(
            report,
            CoastalFloodingReport {
                peak_depth_m: 0.5056964470628459,
                final_depth_m: 0.5056964470628459,
                peak_pressure_pa: 4959.188062588857,
                peak_force_n: 12539.218917838316,
                total_rainfall_depth_m: 1.0,
                total_infiltrated_depth_m: 0.1999999999999943,
                total_runoff_depth_m: 0.2943035529371538,
                conservation_error_m: -5.995204332975845e-15,
            }
        );
        let decaying = coastal_flooding(0.02, 200.0, 0.001, 0.005, 5.0, 0.3).unwrap();
        assert_eq!(
            decaying,
            CoastalFloodingReport {
                peak_depth_m: 2.5124219558999523,
                final_depth_m: 2.5124219558999523,
                peak_pressure_pa: 24638.442773826268,
                peak_force_n: 154755.4114603641,
                total_rainfall_depth_m: 4.0,
                total_infiltrated_depth_m: 0.19999999999998613,
                total_runoff_depth_m: 1.5875780441000484,
                conservation_error_m: -1.2878587085651816e-14,
            }
        );
    }

    /// Test-only structure participant that fails on a chosen
    /// step call and delegates everything else (including
    /// checkpointing of the recorded peaks) to the real
    /// structure-load participant.
    struct FailingStructureLoad {
        inner: StructureLoadParticipant,
        fail_on_call: usize,
        calls: usize,
    }

    impl Participant for FailingStructureLoad {
        fn id(&self) -> &str {
            self.inner.id()
        }

        fn stable_dt(&self) -> f64 {
            self.inner.stable_dt()
        }

        fn step(
            &mut self,
            dt: f64,
            exchange: &[(String, Vec<f64>)],
        ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
            self.calls += 1;
            if self.calls == self.fail_on_call {
                return Err(CouplingError::ParticipantFailed {
                    participant: self.id().to_string(),
                    message: "injected test failure".to_string(),
                });
            }
            self.inner.step(dt, exchange)
        }

        fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
            let mut fields = self.inner.checkpoint_fields();
            fields.push((
                "failing_structure.calls".to_string(),
                vec![self.calls as f64],
            ));
            fields
        }

        fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
            self.inner.restore_fields(fields)?;
            if let Some((_, values)) = fields
                .iter()
                .find(|(name, _)| name == "failing_structure.calls")
            {
                self.calls = values.first().copied().unwrap_or(0.0) as usize;
            }
            Ok(())
        }
    }

    #[test]
    fn coupling_rollback_restores_rain_participant_exactly() {
        let dt = 0.05;
        let mut rain = RainRunoffParticipant::new(0.01, 0.002, 0.01, 0.0, dt);
        let mut structure = StructureLoadParticipant::new(10.0, 0.0, dt);
        let initial_rain = rain.checkpoint_fields();
        {
            let mut participants: [&mut dyn Participant; 2] = [&mut rain, &mut structure];
            run_exchange(&mut participants, dt, 2, &[COASTAL_DEPTH_FIELD.to_string()])
                .expect("two committed rounds must succeed");
        }
        let committed_rain = rain.checkpoint_fields();
        let committed_structure = structure.checkpoint_fields();
        assert_ne!(committed_rain, initial_rain);
        // The failing wrapper wraps the live structure participant
        // (recorded peaks and all) and fails on its first step of
        // the next exchange call, i.e. in the first round, after
        // the rain participant has already stepped for that round.
        let mut failing = FailingStructureLoad {
            inner: structure,
            fail_on_call: 1,
            calls: 0,
        };
        let result = {
            let mut participants: [&mut dyn Participant; 2] = [&mut rain, &mut failing];
            run_exchange(&mut participants, dt, 5, &[COASTAL_DEPTH_FIELD.to_string()])
        };
        let error = result.expect_err("exchange with a failing structure must fail");
        assert!(matches!(error, CouplingError::ParticipantFailed { .. }));
        if let CouplingError::ParticipantFailed { participant, .. } = &error {
            assert_eq!(participant, "structure_load");
        }
        // The failed round is rolled back to its pre-round
        // snapshot exactly: the two committed rounds stay, the
        // failed round leaves no trace in either participant.
        assert_eq!(rain.checkpoint_fields(), committed_rain);
        assert_eq!(failing.inner.checkpoint_fields(), committed_structure);
        assert_eq!(failing.calls, 0);
    }

    #[test]
    fn earthquake_step_acceleration_settles_to_static_deflection() {
        let samples = vec![1.5_f64; 20_001];
        let report = earthquake_response(&samples, 0.01, 1000.0, 10_000.0, 0.1).unwrap();
        let omega = (10_000.0_f64 / 1000.0).sqrt();
        let static_deflection = -1.5 / (omega * omega);
        assert!(close(report.natural_frequency_rad_per_s, omega, 1e-12));
        assert!(close(
            report.equilibrium_displacement_m,
            static_deflection,
            1e-12
        ));
        assert!(close(
            report.terminal_mean_displacement_m,
            static_deflection,
            2e-3,
        ));
        assert!(report.peak_displacement_m > static_deflection.abs());
        let still = earthquake_response(&vec![0.0; 100], 0.01, 1000.0, 10_000.0, 0.1).unwrap();
        assert_eq!(still.peak_displacement_m, 0.0);
    }

    #[test]
    fn bridge_sheds_load_to_survivor_then_collapses_with_equilibrium() {
        let report = bridge_failure(&[100.0, 120.0], 1.0, 40.0, 100.0, 0.0).unwrap();
        assert_eq!(report.failed_path, Some(0));
        assert_eq!(report.failure_time_s, Some(0.0));
        assert_eq!(report.collapse_time_s, Some(1.0));
        assert_eq!(report.survivor_peak_load_n, 120.0);
        assert_eq!(report.peak_load_path1_n, 120.0);
        assert!(report.max_equilibrium_error_n.abs() < 1e-12);
        let survived = bridge_failure(&[80.0], 1.0, 100.0, 100.0, 0.0).unwrap();
        assert_eq!(survived.failure_time_s, None);
        assert_eq!(survived.collapse_time_s, None);
        assert_eq!(survived.survivor_peak_load_n, 0.0);
        let degraded = bridge_failure(&vec![50.0; 101], 1.0, 100.0, 100.0, 1.0).unwrap();
        assert_eq!(degraded.collapse_time_s, Some(76.0));
    }

    #[test]
    fn landslide_factor_of_safety_hand_value_monotone_and_threshold() {
        let slope = 30.0_f64.to_radians();
        let friction = 35.0_f64.to_radians();
        let dry = landslide(0.0, slope, 5000.0, friction, 18_000.0, 2.0).unwrap();
        let expected_dry = (5000.0 + 18_000.0 * 2.0 * slope.cos().powi(2) * friction.tan())
            / (18_000.0 * 2.0 * slope.sin() * slope.cos());
        assert!(close(dry.factor_of_safety, expected_dry, 1e-9));
        assert!(close(dry.factor_of_safety, 1.5336, 1e-3));
        assert!(!dry.slides);
        let wet = landslide(1.0, slope, 5000.0, friction, 18_000.0, 2.0).unwrap();
        let wetter = landslide(3.0, slope, 5000.0, friction, 18_000.0, 2.0).unwrap();
        assert!(wet.factor_of_safety < dry.factor_of_safety);
        assert!(wetter.factor_of_safety < wet.factor_of_safety);
        let critical = dry.critical_water_depth_m.unwrap();
        assert!(critical > 0.0);
        let at_threshold = landslide(critical, slope, 5000.0, friction, 18_000.0, 2.0).unwrap();
        assert!(close(at_threshold.factor_of_safety, 1.0, 1e-9));
    }

    #[test]
    fn aircraft_gust_displacement_matches_analytic_integral() {
        let report = aircraft_flight(10.0, 50.0, 2.0, 5.0, 20.0, 0.01).unwrap();
        let analytic_gust = 5.0 * 20.0 / TAU * (1.0 - (TAU * 10.0 / 20.0).cos());
        assert!(close(report.gust_displacement_m, analytic_gust, 1e-4));
        assert!(close(report.gust_displacement_m, 100.0 / PI, 1e-4));
        assert!(close(report.no_gust_displacement_m, 520.0, 1e-9));
        assert!(report.peak_abs_gust_displacement_m >= analytic_gust - 1e-9);
        assert!(close(report.displacement_m, 520.0 + analytic_gust, 1e-4));
    }

    #[test]
    fn ocean_mass_balance_closes_and_warm_layer_grows_faster() {
        // ocean_ecosystem executes on the coupling graph (one
        // Jacobi round per RK4 step, growth field frozen per
        // round). The growth field is time-independent, so the
        // frozen-round reaction equals the direct same-stage
        // reaction; the deviation test below pins the numbers.
        let warm =
            ocean_ecosystem(20, 10.0, 100.0, 0.1, 1.0, 0.001, 10.0, 1.0, 0.0, 25.0, 0.0).unwrap();
        let cold =
            ocean_ecosystem(20, 10.0, 100.0, 0.1, 1.0, 0.001, 10.0, 1.0, 0.0, 5.0, 0.0).unwrap();
        assert!(warm.conservation_error.abs() < 1e-6);
        assert!(cold.conservation_error.abs() < 1e-6);
        assert!(warm.final_total > cold.final_total);
        assert!(warm.warmest_growth_rate_per_s > cold.warmest_growth_rate_per_s);
        assert!(close(warm.initial_total, 200.0, 1e-9));
        assert!(warm.final_total > warm.initial_total);
        assert!(warm.peak_density > warm.final_mean_density);
    }

    #[test]
    fn freezing_water_kills_a_crowded_population() {
        // No transport: dN/dt = r T N with r T = -0.2 per second, above the
        // carrying capacity as well as below it.
        for density in [2.0, 0.5] {
            let report =
                ocean_ecosystem(4, 10.0, 4.0, 0.0, 0.0, 0.1, 1.0, density, 0.0, -2.0, 0.0).unwrap();
            let expected = density * (-0.8_f64).exp();
            let error = (report.final_mean_density / expected - 1.0).abs();
            assert!(error < 1e-3, "{} vs {expected}", report.final_mean_density);
        }
    }

    #[test]
    fn ocean_migration_matches_pre_migration_numbers() {
        // Reports recorded from the direct implementation before
        // the coupling-graph migration. Jacobi semantics freeze
        // the exchanged growth field for a whole round, whereas
        // the direct RK4 evaluated the reaction with the same
        // growth rates at every stage; because the prescribed
        // temperature profile (and therefore the growth field)
        // is time-independent, the frozen field equals the
        // same-stage field in every round and the measured
        // deviation is exactly zero on every reported quantity.
        // The assertions keep the required bounds explicit: the
        // relative deviation on final totals is far below 1e-6,
        // the balance residual stays below 1e-6, and the
        // warmer-vs-colder ordering is preserved.
        let warm =
            ocean_ecosystem(20, 10.0, 100.0, 0.1, 1.0, 0.001, 10.0, 1.0, 0.0, 25.0, 0.0).unwrap();
        let baseline_warm_final = 1109.2082781204372;
        let warm_relative_deviation =
            (warm.final_total - baseline_warm_final).abs() / baseline_warm_final.abs();
        assert!(warm_relative_deviation < 1e-6);
        assert_eq!(warm.final_total, baseline_warm_final);
        assert_eq!(warm.cumulative_growth, 939.2318777578628);
        assert_eq!(warm.cumulative_boundary_net_flux, -30.023599637425377);
        assert_eq!(warm.peak_density, 5.751208513342959);
        assert_eq!(warm.final_mean_density, 5.546041390602186);
        assert!(warm.conservation_error.abs() < 1e-6);
        let cold =
            ocean_ecosystem(20, 10.0, 100.0, 0.1, 1.0, 0.001, 10.0, 1.0, 0.0, 5.0, 0.0).unwrap();
        assert_eq!(cold.final_total, 294.5379262148315);
        assert_eq!(cold.cumulative_growth, 107.1088709095757);
        assert!(cold.conservation_error.abs() < 1e-6);
        assert!(warm.final_total > cold.final_total);
        let gradient =
            ocean_ecosystem(20, 10.0, 100.0, 0.1, 1.0, 0.001, 10.0, 1.0, 0.5, 25.0, 0.05).unwrap();
        assert_eq!(gradient.final_total, 882.8341367896006);
        assert_eq!(gradient.cumulative_growth, 698.243717043495);
        assert_eq!(gradient.cumulative_boundary_net_flux, -15.409580253894479);
        assert!(gradient.conservation_error.abs() < 1e-6);
    }

    #[test]
    fn planetary_mean_temperature_approaches_orbital_equilibrium() {
        let period = 365.25 * 86_400.0;
        let report = planetary_environment(
            1.496e11,
            period,
            0.1,
            1361.0,
            288.0,
            period / 4.0,
            30.0 * period,
            288.0,
        )
        .unwrap();
        let mean_offset =
            (report.mean_temperature_last_period_k - report.equilibrium_mean_temperature_k).abs();
        assert!(mean_offset < 0.02 * report.equilibrium_mean_temperature_k);
        assert!(report.equilibrium_mean_temperature_k < 288.0);
        assert!(report.min_temperature_k < report.mean_temperature_last_period_k);
        assert!(report.max_temperature_k > report.mean_temperature_last_period_k);
        assert!(close(report.elapsed_periods, 30.0, 1e-9));
    }

    #[test]
    fn wildfire_moisture_blocks_spread_wind_spreads_and_fuel_conserves() {
        let calm = wildfire(11, 5, 10.0, 0.35, 0.30, 0.0, 2.0, 0.1, 20.0, 100.0).unwrap();
        assert_eq!(calm.burned_cells, 1);
        assert_eq!(calm.unburned_cells, 54);
        let windy = wildfire(11, 5, 10.0, 0.35, 0.30, 10.0, 2.0, 0.1, 20.0, 100.0).unwrap();
        assert_eq!(windy.burned_cells, 6);
        assert!(windy.burned_fraction > calm.burned_fraction);
        assert!(windy.conservation_error_kg.abs() < 1e-9);
        assert!(close(windy.initial_fuel_kg, 550.0, 1e-9));
        assert!(close(windy.consumed_fuel_kg, 60.0, 1e-9));
        assert!(close(windy.total_heat_released, 6000.0, 1e-6));
        let wet = wildfire(11, 5, 10.0, 0.90, 0.30, 0.0, 2.0, 0.1, 20.0, 100.0).unwrap();
        assert_eq!(wet.burned_cells, 1);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(matches!(
            coastal_flooding(-1.0, 10.0, 0.0, 0.0, 1.0, 0.0),
            Err(ScenarioError::InvalidInput(_))
        ));
        assert!(matches!(
            landslide(-1.0, 0.5, 1000.0, 0.6, 18_000.0, 2.0),
            Err(ScenarioError::InvalidInput(_))
        ));
        assert!(matches!(
            landslide(0.0, -0.5, 1000.0, 0.6, 18_000.0, 2.0),
            Err(ScenarioError::InvalidInput(_))
        ));
        assert!(matches!(
            earthquake_response(&[1.0], 0.01, 1000.0, 10_000.0, 0.1),
            Err(ScenarioError::InvalidInput(_))
        ));
        assert!(matches!(
            bridge_failure(&[-5.0], 1.0, 100.0, 100.0, 0.0),
            Err(ScenarioError::InvalidInput(_))
        ));
        assert!(matches!(
            wildfire(0, 5, 10.0, 0.2, 0.3, 1.0, 2.0, 0.1, 5.0, 100.0),
            Err(ScenarioError::InvalidInput(_))
        ));
    }
}
