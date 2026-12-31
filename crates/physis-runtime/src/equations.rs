//! Adapters between reusable equation programs and the runtime reporting layer.
//!
//! The CPU equation path (`execute`, and the continuation helper
//! `execute_from_state` used by `resume --model`) advances through
//! [`Session`] with commit/rollback semantics: [`EquationStepper`]
//! advances the accepted [`EquationState`] by exactly one internal
//! step, so a rejected step leaves the accepted state, step count,
//! clock and RNG stream untouched and the failure is reported with
//! the accepted-step count. Scalar/vector programs step via the
//! equations runtime's seeded-clock chunk call
//! (`run_with_initial_at_seeded(.., Some(1))`); isotropic- and
//! thermoelasticity programs step directly through
//! `physis_equations::tensor::Elasticity2d` seeded from the carried
//! state, bypassing the runtime's override rejection.
//!
//! # Equivalence with a direct uninterrupted run
//!
//! Chunking a run into one-step legs re-runs the equations runtime's
//! initialization per step. Three carried replicas make the chunked
//! sequence identical to the uninterrupted run for eligible
//! programs:
//!
//! - compensated clock: [`EquationState`] carries the direct run's
//!   clock error and end-snap threshold across chunks and seeds each
//!   chunk's runtime clock with them (`run_with_initial_at_seeded`),
//!   so internal step sizes and stage times - including second
//!   stages that read `Scalar::Time` - match the direct run
//!   bit-for-bit. The elasticity dispatch advances a plain elapsed
//!   sum instead; the tensor branch reproduces that recurrence
//!   chunk-by-chunk, which is likewise bit-exact.
//! - integrator pinning: automatic selection runs once, at leg
//!   initialization, exactly as in a direct run; every later chunk
//!   forces that recorded choice (`Program::with_integrator`), so a
//!   state-dependent self-diffusion bound cannot switch methods
//!   mid-run when a chunk re-selects.
//! - pointwise DAE projection: the accepted state already lies on
//!   the algebraic manifold at the chunk start time (the previous
//!   step re-solved there), so the per-chunk Newton re-projection
//!   converges on its first residual check without perturbing the
//!   values. Bitwise identity is not claimed for pointwise-DAE
//!   programs: the direct run's persistent stage workspace guesses
//!   each stage solve from the previous accepted state while a fresh
//!   chunk workspace guesses from the current one, and the scaled
//!   Newton termination (1e-12) lets the converged iterates differ
//!   at that level. Equivalence for those programs is therefore
//!   tolerance-level (< 1e-12 drift, steps/time/Courant exact),
//!   asserted in `tests/session_loop.rs`; every other eligible
//!   category above is bit-for-bit.
//!
//! Remaining restriction: non-dispatchable tensor-law programs
//! ([`TensorClassification::TensorLaw`]) stay ineligible - the direct
//! path reports the runtime's explicit not-executed error exactly as
//! before, and the session loop never masks it. Programs whose
//! runtime probe rejects a full-field override chunk (see
//! `session_eligible`) likewise keep the direct path bit-for-bit.
//! The stepper ignores the magnitude of the `dt` passed to `advance`
//! (the equations runtime chooses its internal step); drivers pass
//! the replica step size and reconcile the session clock with
//! [`Session::sync_clock`] after every committed step (see
//! [`drive_session`]). The deterministic equations stepper consumes
//! no randomness, so the session RNG stream is preserved by
//! construction, including across rejected steps.
use std::borrow::Cow;
use std::fmt::{self, Write};
use std::time::Duration;

use physis_discir::{Grid2D, Grid3D, KahanSum, Location, Location3D, Scalar2D, Scalar3D};
use physis_equations::{ElasticityDispatch, Integrator, TensorClassification};

use crate::lower::EquationConfig;
use crate::simulate::{FinalField, FrameSink, Outcome, json_number, json_string};
use crate::{Checkpoint, Session, SimpleRng, StepError, Stepper};

#[derive(Debug)]
pub struct Report {
    integrator: physis_equations::Integrator,
    fields: Vec<Summary>,
    /// Final values for `--checkpoint-out`: a `values` entry mirroring
    /// the selected output field, followed by every declared field
    /// under its own name.
    final_values: Vec<(String, Vec<f64>)>,
    /// Session checkpoint of the run, when it was driven through a
    /// [`Session`] (CPU equation runs); `None` on the direct path.
    checkpoint: Option<Checkpoint>,
}

impl Report {
    /// The final field values carried for checkpoint writing.
    pub fn checkpoint_fields(&self) -> &[(String, Vec<f64>)] {
        &self.final_values
    }

    /// The session checkpoint produced by a `Session`-driven run, if
    /// this report came from one.
    pub fn session_checkpoint(&self) -> Option<&Checkpoint> {
        self.checkpoint.as_ref()
    }
}

#[derive(Debug)]
struct Summary {
    min: f64,
    max: f64,
    mean: f64,
    /// Absent for a derived field, which has no state of its own.
    initial_integral: Option<f64>,
    integral: f64,
}

/// Accepted state of the equations `Session` driver: the current field
/// values plus the authoritative clock.
///
/// `time` is the replica of the equations runtime's compensated clock
/// (see the module documentation); `initial_integrals`, `integrator`
/// and `max_courant` are the running aggregates reported by
/// [`summarize`], seeded from the initialization selection exactly as
/// a direct run seeds them. `clock_error`, `snap` and `ceiling` are
/// the replica-clock internals: `snap` is the leg's constant end-snap
/// threshold (`8 * EPSILON * (duration - start_time)`, matching the
/// runtime's per-`advance` constant), `ceiling` caches the last
/// observed internal step size so constant-step sequences advance in
/// exact ceiling mode.
#[derive(Clone, Debug, PartialEq)]
pub struct EquationState {
    /// Current field values in declaration order, x-fastest per field.
    pub fields: Vec<Vec<f64>>,
    /// Current simulation time (authoritative; the session clock is
    /// synced to this after every committed step).
    pub time: f64,
    /// Per-field integrals of the leg's initial values.
    pub initial_integrals: Vec<f64>,
    /// Integrator selected at leg initialization.
    pub integrator: Integrator,
    /// Maximum Courant estimate over committed steps.
    pub max_courant: f64,
    clock_error: f64,
    snap: f64,
    ceiling: Option<f64>,
}

impl EquationState {
    /// The declared initial state at time 0.
    ///
    /// # Errors
    ///
    /// Propagates the equations runtime's initialization errors.
    pub fn initial(program: &physis_equations::Program) -> Result<Self, String> {
        Ok(Self::from_solution(
            program,
            physis_equations::run_with_initial_at(program, &[], 0.0, Some(0), |_, _, _| Ok(()))?,
        ))
    }

    /// A state seeded from replacement initial fields at `start_time`,
    /// as in checkpoint continuation.
    ///
    /// # Errors
    ///
    /// Propagates the equations runtime's initialization errors
    /// (unknown or duplicate fields, length or finiteness mismatches,
    /// a start time outside the duration).
    pub fn from_fields(
        program: &physis_equations::Program,
        initial: &[(String, Vec<f64>)],
        start_time: f64,
    ) -> Result<Self, String> {
        // Elasticity-dispatch programs reject initial overrides in
        // the equations runtime; build the carried state directly
        // from the declared initial solution with named fields
        // replaced (the tensor stepper then advances it through
        // `tensor::Elasticity2d` seeded from this state).
        if let Some(dispatch) = physis_equations::elasticity_dispatch(program) {
            return Self::from_elasticity_fields(program, &dispatch, initial, start_time);
        }
        Ok(Self::from_solution(
            program,
            physis_equations::run_with_initial_at(
                program,
                initial,
                start_time,
                Some(0),
                |_, _, _| Ok(()),
            )?,
        ))
    }

    fn from_elasticity_fields(
        program: &physis_equations::Program,
        _dispatch: &ElasticityDispatch,
        initial: &[(String, Vec<f64>)],
        start_time: f64,
    ) -> Result<Self, String> {
        // The empty-override probe validates the start time and
        // yields the declared initial values and field lengths.
        let base =
            physis_equations::run_with_initial_at(program, &[], start_time, Some(0), |_, _, _| {
                Ok(())
            })?;
        let declared: Vec<&str> = program.fields().iter().map(|f| f.name.as_str()).collect();
        let mut values = base.values.clone();
        let mut seen: Vec<&str> = Vec::with_capacity(initial.len());
        for (name, replacement) in initial {
            if seen.contains(&name.as_str()) {
                return Err(format!("duplicate initial field '{name}'"));
            }
            seen.push(name);
            let Some(id) = program.fields().iter().position(|f| &f.name == name) else {
                return Err(format!(
                    "unknown initial field '{name}' (declared fields: {})",
                    declared.join(", ")
                ));
            };
            if replacement.len() != values[id].len() {
                return Err(format!(
                    "initial field '{name}' has {} values but the declared field has {} values",
                    replacement.len(),
                    values[id].len()
                ));
            }
            if replacement.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "initial field '{name}' contains a non-finite value"
                ));
            }
            values[id] = replacement.clone();
        }
        // Initial integrals with the elasticity dispatch's formula
        // (see `run_elasticity` in the equations runtime).
        let grid = program.grid();
        let volume: f64 = grid.spacing.iter().product();
        let cells: usize = grid.shape.iter().product();
        let initial_integrals: Vec<f64> = values
            .iter()
            .map(|field_values| {
                if field_values.is_empty() {
                    0.0
                } else {
                    field_values.iter().sum::<f64>() * volume * cells as f64
                        / field_values.len() as f64
                }
            })
            .collect();
        Ok(Self {
            fields: values,
            time: start_time,
            initial_integrals,
            integrator: base.integrator,
            max_courant: base.max_courant,
            clock_error: 0.0,
            snap: 8.0 * f64::EPSILON * (program.duration() - start_time),
            ceiling: None,
        })
    }

    fn from_solution(
        program: &physis_equations::Program,
        solution: physis_equations::Solution,
    ) -> Self {
        Self {
            time: solution.time,
            fields: solution.values,
            initial_integrals: solution.initial_integrals,
            integrator: solution.integrator,
            max_courant: solution.max_courant,
            clock_error: 0.0,
            snap: 8.0 * f64::EPSILON * (program.duration() - solution.time),
            ceiling: None,
        }
    }

    fn named_fields(&self, program: &physis_equations::Program) -> Vec<(String, Vec<f64>)> {
        program
            .fields()
            .iter()
            .zip(&self.fields)
            .map(|(field, values)| (field.name.clone(), values.clone()))
            .collect()
    }

    /// The step size the next internal step is expected to take: the
    /// cached constant step in ceiling mode, clipped to the remaining
    /// horizon, otherwise the remaining horizon (an upper bound; the
    /// runtime picks the actual internal step).
    fn dt_hint(&self, program: &physis_equations::Program) -> f64 {
        let remaining = program.duration() - self.time;
        self.ceiling
            .map_or(remaining, |ceiling| ceiling.min(remaining))
    }
}

/// [`Stepper`] adapter advancing an [`EquationState`] by one internal
/// equations step. See the module documentation for the equivalence
/// argument and eligibility bounds.
pub struct EquationStepper<'a> {
    program: &'a physis_equations::Program,
}

impl<'a> EquationStepper<'a> {
    /// Adapts `program` (borrowed from the owning `EquationConfig`).
    pub fn new(program: &'a physis_equations::Program) -> Self {
        Self { program }
    }
}

/// The program view for one scalar chunk leg: automatic integrator
/// selection is pinned to the choice recorded in `state` at leg
/// initialization (exactly the direct run's single selection), so a
/// state-dependent self-diffusion bound cannot switch methods when
/// a chunk would otherwise re-select from the current state.
fn chunk_program<'a>(
    program: &'a physis_equations::Program,
    state: &EquationState,
) -> Cow<'a, physis_equations::Program> {
    if program.integrator() == Integrator::Auto {
        Cow::Owned(program.clone().with_integrator(state.integrator))
    } else {
        Cow::Borrowed(program)
    }
}

/// Advance one elasticity-dispatch step in `state` through
/// `tensor::Elasticity2d` seeded from the carried fields,
/// reproducing the direct dispatch's per-step rebuild and plain
/// elapsed-sum clock bit-for-bit (see `run_elasticity` in the
/// equations runtime). The temperature field, when present, is
/// seeded from the carried values and held frozen, as in dispatch;
/// an anisotropic stiffness matrix, when present, is seeded from
/// `dispatch.stiffness`, as in dispatch.
fn advance_elasticity(
    program: &physis_equations::Program,
    dispatch: &ElasticityDispatch,
    state: &mut EquationState,
    duration: f64,
) -> Result<(), StepError> {
    let start = state.time;
    let remaining = duration - start;
    let grid = program.grid();
    let (nx, ny) = (grid.shape[0], grid.shape[1]);
    let cells = nx * ny;
    let pairs = |index: usize, expected: usize| -> Result<Vec<[f64; 2]>, StepError> {
        let values = &state.fields[index];
        if values.len() != expected {
            return Err(StepError::Rejected(format!(
                "elasticity state field {} has {} values, expected {expected}",
                program.fields()[index].name,
                values.len()
            )));
        }
        Ok(values.chunks_exact(2).map(|p| [p[0], p[1]]).collect())
    };
    let displacement = pairs(dispatch.displacement, 2 * cells)?;
    let velocity = dispatch
        .velocity
        .map(|index| pairs(index, 2 * cells))
        .transpose()?;
    if state.fields[dispatch.stress].len() != 3 * cells {
        return Err(StepError::Rejected(format!(
            "elasticity state field {} has {} values, expected {}",
            program.fields()[dispatch.stress].name,
            state.fields[dispatch.stress].len(),
            3 * cells
        )));
    }
    if let Some(index) = dispatch.temperature
        && state.fields[index].len() != cells
    {
        return Err(StepError::Rejected(format!(
            "elasticity state field {} has {} values, expected {cells}",
            program.fields()[index].name,
            state.fields[index].len()
        )));
    }
    let h = dispatch.dt.min(remaining);
    if !(h.is_finite() && h > 0.0) {
        return Err(StepError::Rejected(format!(
            "elasticity step did not advance time from {start} (dt {h})"
        )));
    }
    let mut sim = physis_equations::tensor::Elasticity2d::new(
        nx,
        ny,
        grid.spacing[0],
        grid.spacing[1],
        dispatch.rho,
        dispatch.lambda,
        dispatch.mu,
    );
    if let Some(stiffness) = &dispatch.stiffness {
        sim.set_stiffness_matrix(stiffness)
            .map_err(|err| StepError::Rejected(err.to_string()))?;
    }
    sim.set_displacement_values(&displacement);
    if let Some(velocity) = &velocity {
        sim.set_velocity_values(velocity);
    }
    if let Some(index) = dispatch.temperature {
        sim.set_thermal_expansion(dispatch.alpha, dispatch.t_ref);
        sim.set_temperature(&state.fields[index]);
    }
    let stable = sim.stable_dt();
    sim.step(h);
    state.fields[dispatch.displacement] = sim
        .displacement()
        .iter()
        .flat_map(|u| [u[0], u[1]])
        .collect();
    if let Some(index) = dispatch.velocity {
        state.fields[index] = sim.velocity().iter().flat_map(|v| [v[0], v[1]]).collect();
    }
    let mut stress = Vec::with_capacity(3 * cells);
    for j in 0..ny {
        for i in 0..nx {
            let s = sim.stress(i, j);
            stress.extend([s[0][0], s[1][1], s[0][1]]);
        }
    }
    state.fields[dispatch.stress] = stress;
    // The direct dispatch accumulates a plain elapsed sum from the
    // leg start; carried chunk starts reproduce that recurrence.
    let next_time = if h >= remaining { duration } else { start + h };
    if next_time <= start {
        return Err(StepError::Rejected(format!(
            "elasticity step did not advance time from {start} (dt {h})"
        )));
    }
    state.time = next_time;
    let courant = if stable > 0.0 {
        dispatch.dt / stable
    } else {
        0.0
    };
    state.max_courant = state.max_courant.max(courant);
    Ok(())
}

impl Stepper<EquationState> for EquationStepper<'_> {
    fn solver_id(&self) -> &str {
        "physis-equations"
    }

    /// Probes the next internal step by advancing a throwaway chunk
    /// from `state` (the equations runtime chooses the step; there is
    /// no cheaper exact prediction through its public API). Returns
    /// 0 when at the horizon or when the probe step fails - the
    /// subsequent `advance` surfaces the underlying error with
    /// rollback intact.
    fn stable_dt(&self, state: &EquationState) -> f64 {
        if state.time >= self.program.duration() {
            return 0.0;
        }
        if let Some(dispatch) = physis_equations::elasticity_dispatch(self.program) {
            let h = dispatch.dt.min(self.program.duration() - state.time);
            return if h.is_finite() && h > 0.0 { h } else { 0.0 };
        }
        let chunk = chunk_program(self.program, state);
        match physis_equations::run_with_initial_at_seeded(
            &chunk,
            &state.named_fields(self.program),
            state.time,
            state.clock_error,
            state.snap,
            Some(1),
            |_, _, _| Ok(()),
        ) {
            Ok((result, _)) if result.steps > 0 => (result.time - state.time).max(0.0),
            _ => 0.0,
        }
    }

    /// Advances exactly one internal equations step, ignoring the
    /// magnitude of `dt` beyond requiring it positive and finite (the
    /// runtime chooses the actual step; [`drive_session`] passes the
    /// replica step size and syncs the session clock afterwards).
    /// The session RNG is not consumed. On failure the candidate
    /// state (a session-owned clone) is discarded by the session, so
    /// the accepted state is preserved.
    fn advance(
        &self,
        state: &mut EquationState,
        dt: f64,
        _rng: &mut SimpleRng,
    ) -> Result<(), StepError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(StepError::Rejected(format!(
                "dt must be positive and finite, got {dt}"
            )));
        }
        if state
            .fields
            .iter()
            .flat_map(|field| field.iter())
            .any(|v| !v.is_finite())
        {
            return Err(StepError::NonFiniteState);
        }
        let program = self.program;
        let duration = program.duration();
        let start = state.time;
        if start.partial_cmp(&duration) != Some(std::cmp::Ordering::Less) {
            return Err(StepError::Rejected(
                "equation state is already at the program horizon".into(),
            ));
        }
        // Elasticity dispatch programs reject initial overrides in
        // the equations runtime; step them directly through the
        // tensor library from the carried state instead.
        if let Some(dispatch) = physis_equations::elasticity_dispatch(program) {
            return advance_elasticity(program, &dispatch, state, duration);
        }
        let chunk = chunk_program(program, state);
        let (result, final_clock_error) = physis_equations::run_with_initial_at_seeded(
            &chunk,
            &state.named_fields(program),
            start,
            state.clock_error,
            state.snap,
            Some(1),
            |_, _, _| Ok(()),
        )
        .map_err(StepError::Rejected)?;
        if result.steps == 0 {
            return Err(StepError::Rejected(
                "internal equation step made no progress".into(),
            ));
        }
        if result.integrator != state.integrator {
            return Err(StepError::Rejected(format!(
                "integrator selection changed from {:?} to {:?} mid-run; Session stepping requires a state-independent selection",
                state.integrator, result.integrator
            )));
        }
        // The seeded chunk clock starts from the carried replica, so
        // its internal times (and stage times) are the direct run's;
        // adopt them directly and carry the returned clock error.
        let remaining = duration - start;
        let (next_time, dt_used) = if result.time >= duration {
            (duration, remaining)
        } else if let Some(ceiling) = state.ceiling {
            let assumed = ceiling.min(remaining);
            if result.time == start + (assumed - state.clock_error) {
                (result.time, assumed)
            } else {
                state.ceiling = None;
                (result.time, (result.time - start) + state.clock_error)
            }
        } else {
            (result.time, (result.time - start) + state.clock_error)
        };
        if next_time <= start {
            return Err(StepError::Rejected(format!(
                "internal equation step did not advance time from {start} (dt {dt_used})"
            )));
        }
        if state.ceiling.is_none() && result.time < duration {
            state.ceiling = Some(dt_used);
        }
        state.clock_error = final_clock_error;
        state.fields = result.values;
        state.time = next_time;
        state.max_courant = state.max_courant.max(result.max_courant);
        Ok(())
    }
}

/// Drives `session` with `stepper` to the program horizon or `cap`
/// internal steps, whichever comes first, reporting due frames to
/// `sink` exactly as the direct observer did (step index and field
/// after each accepted internal step). The session clock is synced
/// to the state clock after every commit.
///
/// # Errors
///
/// A rejected step returns a message naming the attempted step and
/// the accepted-step count preserved by rollback; the accepted state
/// in `session` is unchanged and the session stays usable. Frame
/// encoding and sink failures propagate as their raw messages, as on
/// the direct path.
pub fn drive_session(
    config: &EquationConfig,
    session: &mut Session<EquationState>,
    stepper: &EquationStepper<'_>,
    cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<(), String> {
    let duration = config.program.duration();
    while session.state().time < duration
        && cap.is_none_or(|cap| session.step_count() < u64::from(cap))
    {
        let hint = session.state().dt_hint(&config.program);
        let accepted = session.step_count();
        if let Err(error) = session.step(stepper, hint) {
            return Err(format!(
                "equation step {} failed after {accepted} accepted step(s); accepted state preserved: {error}",
                accepted + 1
            ));
        }
        session.sync_clock(session.state().time);
        let step = usize::try_from(session.step_count()).unwrap_or(usize::MAX);
        if sink.due(step) {
            sink.record(
                step,
                session.state().time,
                &frame(config, &session.state().fields, session.state().time)?,
            )?;
        }
    }
    Ok(())
}

fn solution_from_session(session: &Session<EquationState>) -> physis_equations::Solution {
    let state = session.state();
    physis_equations::Solution {
        integrator: state.integrator,
        values: state.fields.clone(),
        initial_integrals: state.initial_integrals.clone(),
        steps: usize::try_from(session.step_count()).unwrap_or(usize::MAX),
        time: state.time,
        max_courant: state.max_courant,
    }
}

/// The index and name of the field to write: a declared field, or one of the
/// program's derived fields after them.
pub fn output_index(program: &physis_equations::Program, name: &str) -> Option<usize> {
    output_names(program).position(|n| n == name)
}

fn output_names(program: &physis_equations::Program) -> impl Iterator<Item = &str> {
    program
        .field_names()
        .chain(program.derived().iter().map(|f| f.name.as_str()))
}

fn output_values<'a>(
    config: &EquationConfig,
    values: &'a [Vec<f64>],
    time: f64,
) -> Result<Cow<'a, [f64]>, String> {
    match values.get(config.output) {
        Some(field) => Ok(Cow::Borrowed(field)),
        None => config
            .program
            .derived_values(config.output - values.len(), values, time)
            .map(Cow::Owned),
    }
}

fn checkpoint_field_list(
    config: &EquationConfig,
    values: &[Vec<f64>],
    time: f64,
) -> Result<Vec<(String, Vec<f64>)>, String> {
    let program = &config.program;
    let mut fields = Vec::with_capacity(values.len() + 1);
    let output = output_values(config, values, time)?;
    fields.push(("values".to_string(), output.into_owned()));
    for (field, field_values) in program.fields().iter().zip(values) {
        fields.push((field.name.clone(), field_values.clone()));
    }
    Ok(fields)
}

fn attach_session_checkpoint(
    config: &EquationConfig,
    session: &Session<EquationState>,
    outcome: &mut Outcome,
) -> Result<(), String> {
    let mut checkpoint = session.checkpoint(
        "physis-equations",
        checkpoint_field_list(config, &session.state().fields, session.state().time)?,
    );
    // The equations stepper is deterministic and consumes no session
    // RNG; keep the legacy checkpoint `rng_state` of 0 that
    // `run --checkpoint-out` has always written (and `resume` pins).
    checkpoint.rng_state = 0;
    outcome
        .equations
        .as_mut()
        .expect("equation results")
        .checkpoint = Some(checkpoint);
    Ok(())
}

/// Whether `program` may advance through the session-chunked path
/// with results identical to a direct run (see the module docs).
///
/// Time-dependent terms, automatic integrator selection with a
/// state-dependent diffusion bound, and pointwise-algebraic (DAE)
/// programs are all eligible: the seeded compensated clock, the
/// pinned integrator and the idempotent re-projection carry the
/// direct run's numerics across chunks. Isotropic,
/// thermoelasticity, and anisotropic elasticity programs step
/// through the tensor branch and are
/// likewise eligible. The remaining exclusions are empirical: a
/// non-dispatchable tensor-law program keeps the direct path (whose
/// explicit not-executed error must surface verbatim), as does any
/// program whose initialization probe rejects a full-field override
/// chunk.
fn session_eligible(program: &physis_equations::Program) -> bool {
    match program.tensor_classification() {
        TensorClassification::TensorLaw { .. } => false,
        TensorClassification::IsotropicElasticity2d { .. }
        | TensorClassification::ThermoElastic2d { .. }
        | TensorClassification::AnisotropicElasticity2d { .. } => {
            // The tensor branch steps from carried state; eligibility
            // only needs the declared initial state to build.
            physis_equations::run_with_initial_at(program, &[], 0.0, Some(0), |_, _, _| Ok(()))
                .is_ok()
        }
        TensorClassification::None => {
            // Empirical bounds check: the runtime must accept a
            // full-field override chunk at the initial state.
            let Ok(initial) =
                physis_equations::run_with_initial_at(program, &[], 0.0, Some(0), |_, _, _| Ok(()))
            else {
                return false;
            };
            let named: Vec<(String, Vec<f64>)> = program
                .fields()
                .iter()
                .zip(&initial.values)
                .map(|(field, values)| (field.name.clone(), values.clone()))
                .collect();
            physis_equations::run_with_initial_at(program, &named, 0.0, Some(0), |_, _, _| Ok(()))
                .is_ok()
        }
    }
}

/// The output field of a solution, whose `values` are indexed by field.
pub fn frame(
    config: &EquationConfig,
    values: &[Vec<f64>],
    time: f64,
) -> Result<FinalField, String> {
    let g = config.program.grid();
    let name = output_names(&config.program)
        .nth(config.output)
        .ok_or("unknown output field")?
        .to_owned();
    let values = output_values(config, values, time)?;
    let [nx, ny, nz] = g.shape;
    let [x, y, z] = g.origin;
    let [hx, hy, hz] = g.spacing;
    let (x1, y1, z1) = (x + nx as f64 * hx, y + ny as f64 * hy, z + nz as f64 * hz);
    if g.dim == 2 {
        let grid = Grid2D::new(x, y, x1, y1, nx, ny).map_err(|err| err.to_string())?;
        let mut field = Scalar2D::new(grid, Location::Cell);
        for (i, &value) in values.iter().enumerate() {
            field.set(i % nx, i / nx, [value]);
        }
        Ok(FinalField::TwoD { name, field })
    } else {
        let grid = Grid3D::new(x, y, z, x1, y1, z1, nx, ny, nz).map_err(|err| err.to_string())?;
        let mut field = Scalar3D::new(grid, Location3D::Cell);
        for (i, &value) in values.iter().enumerate() {
            field.set(i % nx, i / nx % ny, i / (nx * ny), [value]);
        }
        Ok(FinalField::ThreeD { name, field })
    }
}

pub(crate) fn execute(
    config: &EquationConfig,
    cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    if session_eligible(&config.program) {
        let stepper = EquationStepper::new(&config.program);
        let mut session = Session::new(EquationState::initial(&config.program)?, 0);
        drive_session(config, &mut session, &stepper, cap, sink)?;
        let mut outcome = summarize(config, solution_from_session(&session), "cpu".into())?;
        attach_session_checkpoint(config, &session, &mut outcome)?;
        return Ok(outcome);
    }
    let result = physis_equations::run(&config.program, cap, |step, time, values| {
        if sink.due(step) {
            sink.record(step, time, &frame(config, values, time)?)?;
        }
        Ok(())
    })?;
    summarize(config, result, "cpu".into())
}

/// Runs a CPU continuation leg from replacement initial fields at an
/// absolute start time, through a [`Session`] when the program is
/// session-eligible and through the direct runtime call otherwise;
/// either way the returned outcome is the leg's summary, identical
/// to summarizing the corresponding `run_with_initial_at` solution.
/// `steps_to_run` caps internal steps exactly as in the direct call.
///
/// # Errors
///
/// Propagates initialization errors verbatim and reports rejected
/// steps with the leg's accepted-step count (see [`drive_session`]).
pub fn execute_from_state(
    config: &EquationConfig,
    initial: &[(String, Vec<f64>)],
    start_time: f64,
    steps_to_run: Option<usize>,
) -> Result<Outcome, String> {
    if session_eligible(&config.program) {
        let stepper = EquationStepper::new(&config.program);
        let mut session = Session::new(
            EquationState::from_fields(&config.program, initial, start_time)?,
            0,
        );
        session.sync_clock(start_time);
        let cap = steps_to_run.map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        let mut no_frames = crate::simulate::NoFrames;
        drive_session(config, &mut session, &stepper, cap, &mut no_frames)?;
        let mut outcome = summarize(config, solution_from_session(&session), "cpu".into())?;
        attach_session_checkpoint(config, &session, &mut outcome)?;
        return Ok(outcome);
    }
    let result = physis_equations::run_with_initial_at(
        &config.program,
        initial,
        start_time,
        steps_to_run,
        |_, _, _| Ok(()),
    )?;
    summarize(config, result, "cpu".into())
}

pub fn summarize(
    config: &EquationConfig,
    result: physis_equations::Solution,
    backend: String,
) -> Result<Outcome, String> {
    let volume = config.program.grid().spacing.iter().product::<f64>();
    let mut summaries = Vec::new();
    let active = config.program.active_cells();
    let derived = (0..config.program.derived().len())
        .map(|i| {
            config
                .program
                .derived_values(i, &result.values, result.time)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial_integrals = result.initial_integrals.iter().copied().map(Some);
    for (values, initial_integral) in result
        .values
        .iter()
        .chain(&derived)
        .zip(initial_integrals.chain(std::iter::repeat(None)))
    {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut total = KahanSum::new();
        let mut mean = KahanSum::new();
        for (i, &v) in values.iter().enumerate() {
            if config.program.active_mask().is_some_and(|m| !m[i]) {
                continue;
            }
            min = min.min(v);
            max = max.max(v);
            total.add(v * volume);
            mean.add(v / active as f64);
        }
        let integral = total.value();
        let mean = mean.value();
        if !integral.is_finite() || !mean.is_finite() {
            return Err("non-finite equation field summary".into());
        }
        summaries.push(Summary {
            min,
            max,
            mean,
            initial_integral,
            integral,
        });
    }
    let final_values = checkpoint_field_list(config, &result.values, result.time)?;
    Ok(Outcome {
        backend,
        steps: result.steps,
        simulated_seconds: result.time,
        max_courant: result.max_courant,
        conservation: Default::default(),
        sphere_mean: 0.,
        water_mean: 0.,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        population: None,
        surrogate: None,
        equations: Some(Report {
            integrator: result.integrator,
            fields: summaries,
            final_values,
            checkpoint: None,
        }),
        field: Some(frame(config, &result.values, result.time)?),
    })
}

pub(crate) fn report(
    f: &mut fmt::Formatter<'_>,
    config: &EquationConfig,
    outcome: &Outcome,
) -> fmt::Result {
    let p = &config.program;
    let g = p.grid();
    let report = outcome.equations.as_ref().expect("equation results");
    let (solver, method) = p.solver(report.integrator);
    writeln!(f, "solver: {solver} ({method})")?;
    writeln!(f, "backend: {}", outcome.backend)?;
    writeln!(
        f,
        "grid: {} cells",
        g.shape[..g.dim]
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" x ")
    )?;
    if p.active_mask().is_some() {
        writeln!(f, "active cells: {}", p.active_cells())?;
    }
    writeln!(f, "steps: {}", outcome.steps)?;
    writeln!(f, "simulated seconds: {}", outcome.simulated_seconds)?;
    writeln!(f, "max CFL: {}", outcome.max_courant)?;
    for (name, summary) in output_names(p).zip(&report.fields) {
        write!(
            f,
            "{name} (SI): min {}, mean {}, max {}, integral ",
            summary.min, summary.mean, summary.max
        )?;
        if let Some(initial) = summary.initial_integral {
            write!(f, "{initial} -> ")?;
        }
        writeln!(f, "{}", summary.integral)?;
    }
    Ok(())
}

pub(crate) fn json(out: &mut String, config: &EquationConfig, outcome: &Outcome) {
    let p = &config.program;
    let g = p.grid();
    let report = outcome.equations.as_ref().expect("equation results");
    let (solver, method) = p.solver(report.integrator);
    writeln!(out, "  \"solver\": \"{solver} ({method})\",").unwrap();
    let boundary = if g.periodic { "periodic" } else { "no_flux" };
    writeln!(out, "  \"boundary\": \"{boundary}\",").unwrap();
    writeln!(
        out,
        "  \"output_field\": {},",
        json_string(output_names(p).nth(config.output).unwrap_or_default())
    )
    .unwrap();
    if p.active_mask().is_some() {
        writeln!(out, "  \"active_cells\": {},", p.active_cells()).unwrap();
    }
    out.push_str("  \"grid\": {");
    for (i, axis) in ["x", "y", "z"].into_iter().take(g.dim).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(
            out,
            "\"n{axis}\": {}, \"d{axis}\": {}",
            g.shape[i],
            json_number(g.spacing[i])
        )
        .unwrap();
    }
    out.push_str("},\n  \"fields\": {");
    let units = p
        .fields()
        .iter()
        .map(|f| &f.unit)
        .chain(p.derived().iter().map(|f| &f.unit));
    for (i, ((name, unit), s)) in output_names(p).zip(units).zip(&report.fields).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let ops = p
            .operators(i)
            .map(json_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            out,
            concat!(
                "\n    {}: {{\"declared_unit\": {}, \"evolved\": {}, \"operators\": [{}], ",
                "\"min_si\": {}, \"mean_si\": {}, \"max_si\": {}, ",
                "\"initial_integral_si\": {}, \"integral_si\": {}}}"
            ),
            json_string(name),
            json_string(unit),
            p.evolved().any(|id| id == i),
            ops,
            json_number(s.min),
            json_number(s.mean),
            json_number(s.max),
            s.initial_integral
                .map_or_else(|| "null".to_owned(), json_number),
            json_number(s.integral)
        )
        .unwrap();
    }
    out.push_str("\n  },\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::{self, Config};

    fn config_from(source: &str, grid: Option<usize>) -> EquationConfig {
        let items = physis_syntax::parse(source).expect("test source parses");
        match lower::lower_with_grid(&items, grid).expect("test source lowers") {
            Config::Equations(config) => *config,
            _ => panic!("test source must lower to equations"),
        }
    }

    #[test]
    fn session_loop_matches_direct_run_bitwise_on_oscillator() {
        let config = config_from(
            include_str!("../../../examples/equations/oscillator.phys"),
            None,
        );
        let direct =
            physis_equations::run(&config.program, None, |_, _, _| Ok(())).expect("direct run");
        let stepper = EquationStepper::new(&config.program);
        let mut session = Session::new(
            EquationState::initial(&config.program).expect("initial state"),
            0,
        );
        let mut sink = crate::simulate::NoFrames;
        drive_session(&config, &mut session, &stepper, None, &mut sink).expect("session run");
        let state = session.state();
        assert_eq!(
            state.fields, direct.values,
            "field values must be bitwise identical"
        );
        assert_eq!(state.time, direct.time);
        assert_eq!(state.integrator, direct.integrator);
        assert_eq!(state.max_courant, direct.max_courant);
        assert_eq!(state.initial_integrals, direct.initial_integrals);
        assert_eq!(usize::try_from(session.step_count()).unwrap(), direct.steps);
        assert_eq!(
            session.time(),
            state.time,
            "session clock must mirror the state clock"
        );
        // The attached session checkpoint matches the legacy
        // checkpoint-out format (step/time from the session, legacy
        // rng_state 0, values + per-field entries).
        let mut outcome =
            summarize(&config, solution_from_session(&session), "cpu".into()).expect("summarize");
        attach_session_checkpoint(&config, &session, &mut outcome).unwrap();
        let report = outcome.equations.as_ref().expect("report");
        let checkpoint = report.session_checkpoint().expect("session checkpoint");
        assert_eq!(checkpoint.solver_id, "physis-equations");
        assert_eq!(checkpoint.step, direct.steps as u64);
        assert_eq!(checkpoint.time, direct.time);
        assert_eq!(checkpoint.rng_state, 0);
        assert_eq!(checkpoint.fields, report.checkpoint_fields());
        assert_eq!(checkpoint.fields[0].0, "values");
    }

    #[test]
    fn rejected_step_preserves_accepted_state_and_session_stays_usable() {
        // u' = u^2 blows up in finite time; the stability-limited
        // discrete trajectory grows geometrically and overflows after
        // finitely many accepted steps, exercising rollback on a
        // non-finite failure.
        let source = concat!(
            "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
            "field u : Scalar<1> @Cell over P = 1<1>\n",
            "law Blow() over P { \u{2202}u/\u{2202}t == u * u / 1<s> }\n",
            "solve BlowUp for 10<s> { timestep: local_cfl(max_courant: 0.5) }",
        );
        let config = config_from(source, Some(2));
        let stepper = EquationStepper::new(&config.program);
        let mut session = Session::new(
            EquationState::initial(&config.program).expect("initial state"),
            0,
        );
        let mut accepted = 0u64;
        loop {
            let before_state = session.state().clone();
            let before_step = session.step_count();
            let before_time = session.time();
            let before_rng = session.rng_state();
            let hint = session.state().dt_hint(&config.program);
            match session.step(&stepper, hint) {
                Ok(()) => {
                    session.sync_clock(session.state().time);
                    accepted += 1;
                    assert!(accepted < 20_000, "blow-up program must fail");
                }
                Err(error) => {
                    assert!(accepted >= 1, "some steps must be accepted before blow-up");
                    assert_eq!(
                        session.state(),
                        &before_state,
                        "accepted state must be preserved"
                    );
                    assert_eq!(session.step_count(), before_step);
                    assert_eq!(session.time(), before_time);
                    assert_eq!(session.rng_state(), before_rng);
                    assert!(matches!(error, StepError::Rejected(_)), "got {error:?}");
                    // The runtime rejects the step once the blow-up
                    // makes a representable step impossible (its
                    // message names the non-finite/stalling step).
                    assert!(
                        error.to_string().contains("non-finite")
                            || error.to_string().contains("cannot advance time"),
                        "got {error}"
                    );
                    break;
                }
            }
        }
        // Driving again through the helper reports the same rollback
        // with the accepted count, and still changes nothing.
        let before_state = session.state().clone();
        let mut sink = crate::simulate::NoFrames;
        let message = drive_session(&config, &mut session, &stepper, None, &mut sink)
            .expect_err("drive must fail");
        assert!(message.contains("accepted step(s)"), "{message}");
        assert!(
            message.contains(&format!("after {accepted} accepted")),
            "{message}"
        );
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.step_count(), accepted);
    }

    #[test]
    fn time_dependent_program_is_session_eligible() {
        // The seeded compensated clock carries stage times across
        // chunks, so explicit time forcing keeps the direct numerics.
        let source = concat!(
            "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
            "field y : Scalar<1> @Cell over P = 1<1>\n",
            "law Decay() over P { \u{2202}y/\u{2202}t == -y / 1<s> + (t / 1<s>) / 1<s> }\n",
            "solve Run for 1<s> { timestep: fixed(dt: 1<ms>) }",
        );
        let config = config_from(source, Some(2));
        assert!(session_eligible(&config.program));
    }

    #[test]
    fn auto_selection_with_state_dependent_coefficient_is_session_eligible() {
        // Automatic selection runs once at leg initialization and is
        // pinned for later chunks, so a state-dependent coefficient
        // cannot switch methods mid-run.
        let source = concat!(
            "domain P : Volume2D<m> [box: (0..1, 0..1)]\n",
            "field temp : Scalar<K> @Cell over P = 300<K>\n",
            "law Heat() over P { \u{2202}temp/\u{2202}t == div((0.01<m\u{00B2}/s> * (1 + temp / 1<K>)) * grad(temp)) }\n",
            "solve Relax for 0.1<s> { integrator: auto }",
        );
        let config = config_from(source, Some(3));
        assert!(session_eligible(&config.program));
    }
}
