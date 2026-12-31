//! General multiphysics coupling primitives built on runtime
//! checkpoint fields.
//!
//! A participant is any solver that can advance its own state by a
//! small step, consume exchange fields produced by other
//! participants, offer new exchange fields, and snapshot and
//! restore its full state through named floating point fields (the
//! same field representation used by the runtime checkpoint
//! format in the checkpoint module).
//!
//! # Exchange semantics
//!
//! run_exchange performs Jacobi-style exchange rounds. In each
//! round every participant subcycles against the exchange fields
//! collected at the end of the previous round (an empty slice in
//! the first round). The exchange slice passed to every step call
//! in a round is therefore frozen for the whole round. Outputs
//! produced during a round are collected (filtered to the
//! requested exchange fields, keeping the latest value per field
//! name) and become the inputs of the next round.
//!
//! Exchange fields form one flat namespace shared by all
//! participants. Participants should namespace their field names
//! (for example a.temp and b.temp) so that two participants do
//! not overwrite each other in the collection.
//!
//! # Rollback guarantee
//!
//! At the start of every round all participants are snapshotted
//! via checkpoint_fields. If any participant step fails during
//! the round, every participant is restored from its pre-round
//! snapshot via restore_fields and the failure is returned. An
//! exchange round is all-or-nothing: earlier successful rounds
//! stay committed, and a failed round leaves no trace in any
//! participant whose checkpoint and restore round-trip its full
//! continuation state. If a restore itself fails, all remaining
//! restores are still attempted and the extra failures are
//! appended to the returned message.
//!
//! # Scope
//!
//! This module provides the exchange driver and a one-dimensional
//! conservative remapping helper. It does not schedule work in
//! parallel, perform implicit (simultaneous) coupling solves, or
//! remap fields in higher dimensions. Participants that need a
//! simultaneous solve must iterate exchange rounds themselves or
//! extend this driver.

use std::error::Error;
use std::fmt;

/// Failure of a coupling operation, a grid used for remapping, or
/// an individual participant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CouplingError {
    /// Field lengths do not agree with the grids they live on.
    DimensionMismatch(String),
    /// A participant rejected a step. The exchange round that
    /// contained the step was rolled back before this error was
    /// returned.
    ParticipantFailed {
        /// Identifier of the participant that failed, as reported
        /// by its id method.
        participant: String,
        /// Human readable failure message.
        message: String,
    },
    /// The exchange driver itself could not proceed, for example
    /// because the exchange time step or a reported stable time
    /// step was not positive and finite.
    ExchangeFailed(String),
    /// Remapping edges were missing, non-finite, or not strictly
    /// increasing.
    InvalidGrid(String),
}

impl fmt::Display for CouplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CouplingError::DimensionMismatch(message) => {
                write!(f, "dimension mismatch: {message}")
            }
            CouplingError::ParticipantFailed {
                participant,
                message,
            } => write!(f, "participant {participant} failed: {message}"),
            CouplingError::ExchangeFailed(message) => {
                write!(f, "exchange failed: {message}")
            }
            CouplingError::InvalidGrid(message) => {
                write!(f, "invalid grid: {message}")
            }
        }
    }
}

impl Error for CouplingError {}

/// One solver participating in coupled exchange rounds.
///
/// Implementations must keep checkpoint_fields and restore_fields
/// exact inverses for all state relevant to continuation:
/// restoring the fields produced by checkpoint_fields must return
/// the participant to the state it had when the snapshot was
/// taken. The rollback guarantee of run_exchange relies on this
/// contract.
pub trait Participant {
    /// Stable identifier used in reports and error messages.
    fn id(&self) -> &str;

    /// Largest time step this participant considers stable for
    /// its own subcycling, or infinity for no limit. A NaN or
    /// nonpositive value aborts the round before any step in that
    /// round with CouplingError::ExchangeFailed.
    fn stable_dt(&self) -> f64;

    /// Advance the participant state by dt, consuming the frozen
    /// exchange fields of the current round (empty in the first
    /// round). Returns the fields offered to other participants;
    /// run_exchange filters them to the requested exchange fields
    /// and makes the latest value per field name available in the
    /// next round. On error the participant state may be partly
    /// advanced: run_exchange restores every participant from its
    /// pre-round snapshot before returning the failure.
    fn step(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError>;

    /// A later substep of the same round: `exchange` is still what
    /// the round started with. The default steps against it as it
    /// is. A participant that advances its own copy of a partner
    /// must go on from that copy instead.
    fn substep(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        self.step(dt, exchange)
    }

    /// Snapshot the full continuation state as named fields.
    /// Field names should be namespaced by participant (see the
    /// module documentation) when the same field names are also
    /// used for exchange.
    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)>;

    /// Restore a snapshot previously produced by
    /// checkpoint_fields. Must accept exactly the fields that
    /// checkpoint_fields produced for this participant.
    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError>;
}

/// Summary of a successful run_exchange call.
#[derive(Debug, Clone, PartialEq)]
pub struct ExchangeReport {
    /// Number of completed exchange rounds.
    pub exchanges: usize,
    /// Total substeps taken by each participant over all
    /// completed rounds, in participant order.
    pub substeps_per_participant: Vec<usize>,
    /// Total advanced time: completed rounds times the exchange
    /// time step.
    pub time: f64,
}

fn validate_edges(label: &str, edges: &[f64]) -> Result<(), CouplingError> {
    if edges.len() < 2 {
        return Err(CouplingError::InvalidGrid(format!(
            "{label} must contain at least two edges, got {}",
            edges.len()
        )));
    }
    for pair in edges.windows(2) {
        if !pair[0].is_finite() || !pair[1].is_finite() || pair[1] <= pair[0] {
            return Err(CouplingError::InvalidGrid(format!(
                "{label} edges must be finite and strictly increasing, found {} followed by {}",
                pair[0], pair[1]
            )));
        }
    }
    Ok(())
}

/// Conservatively remap cell-average values from a source grid to
/// a target grid in one dimension.
///
/// values holds one cell average per source cell, so its length
/// must equal the source edge count minus one. Both edge arrays
/// must contain at least two finite, strictly increasing entries.
/// The returned vector holds one cell average per target cell.
///
/// Each target cell average is the integral of the piecewise
/// constant source field over the overlap of the target cell with
/// the source range, divided by the full target cell width. When
/// the target grid covers the source range, the total integral
/// is conserved exactly (to floating point roundoff). Partial
/// coverage is allowed: the integral over the covered part is
/// preserved, source material outside the target range is
/// dropped, and target cells (or parts of cells) outside the
/// source range contribute zero to the integral, which dilutes
/// their averages over their full width.
///
/// # Errors
///
/// CouplingError::InvalidGrid if either edge array has fewer
/// than two entries, contains a non-finite entry, or is not
/// strictly increasing. CouplingError::DimensionMismatch if the
/// number of values does not match the number of source cells.
/// CouplingError::ExchangeFailed if a value is non-finite.
pub fn conservative_remap_1d(
    values: &[f64],
    source_edges: &[f64],
    target_edges: &[f64],
) -> Result<Vec<f64>, CouplingError> {
    validate_edges("source", source_edges)?;
    validate_edges("target", target_edges)?;
    let source_cells = source_edges.len() - 1;
    if values.len() != source_cells {
        return Err(CouplingError::DimensionMismatch(format!(
            "got {} values for {source_cells} source cells",
            values.len()
        )));
    }
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(CouplingError::ExchangeFailed(format!(
                "non-finite value at index {index}: {value}"
            )));
        }
    }
    let mut result = vec![0.0; target_edges.len() - 1];
    let mut source_index = 0usize;
    for (target_index, pair) in target_edges.windows(2).enumerate() {
        let target_start = pair[0];
        let target_end = pair[1];
        while source_index < values.len() && source_edges[source_index + 1] <= target_start {
            source_index += 1;
        }
        let mut integral = 0.0;
        let mut overlapping = source_index;
        while overlapping < values.len() && source_edges[overlapping] < target_end {
            let overlap = source_edges[overlapping + 1].min(target_end)
                - source_edges[overlapping].max(target_start);
            if overlap > 0.0 {
                integral += overlap * values[overlapping];
            }
            overlapping += 1;
        }
        result[target_index] = integral / (target_end - target_start);
    }
    Ok(result)
}

fn upsert_field(fields: &mut Vec<(String, Vec<f64>)>, name: String, values: Vec<f64>) {
    if let Some(existing) = fields
        .iter_mut()
        .find(|(field_name, _)| *field_name == name)
    {
        existing.1 = values;
    } else {
        fields.push((name, values));
    }
}

/// Advance all participants through exchange rounds with
/// subcycling and all-or-nothing rollback per round.
///
/// In each round, the number of substeps for a participant is the
/// ceiling of exchange_dt divided by its reported stable_dt, and
/// each substep uses the substep size
/// exchange_dt divided by that count. Participants step against
/// the frozen exchange fields collected at the end of the
/// previous round (empty in the first round); see the module
/// documentation for the Jacobi semantics and the flat field
/// namespace.
///
/// At the start of each round every participant is snapshotted
/// through checkpoint_fields. If any step fails, all
/// participants are restored from the pre-round snapshots and
/// the failure is returned as
/// CouplingError::ParticipantFailed naming the failing
/// participant. Successful rounds before the failed round stay
/// committed. Restore failures do not stop the remaining
/// restores; they are appended to the returned message.
///
/// # Errors
///
/// CouplingError::ExchangeFailed if exchange_dt is not positive
/// and finite, or if a participant reports a stable_dt that is
/// NaN or not positive (detected before any participant is
/// stepped in that round). CouplingError::ParticipantFailed if
/// a participant step rejects. The report counts only completed
/// rounds and substeps taken in completed rounds.
pub fn run_exchange(
    participants: &mut [&mut dyn Participant],
    exchange_dt: f64,
    exchanges: usize,
    exchange_fields: &[String],
) -> Result<ExchangeReport, CouplingError> {
    if !exchange_dt.is_finite() || exchange_dt <= 0.0 {
        return Err(CouplingError::ExchangeFailed(format!(
            "exchange_dt must be positive and finite, got {exchange_dt}"
        )));
    }
    let mut substeps_per_participant = vec![0usize; participants.len()];
    let mut completed = 0usize;
    let mut round_inputs: Vec<(String, Vec<f64>)> = Vec::new();
    for _round in 0..exchanges {
        let snapshots: Vec<Vec<(String, Vec<f64>)>> =
            participants.iter().map(|p| p.checkpoint_fields()).collect();
        let mut substep_counts: Vec<usize> = Vec::with_capacity(participants.len());
        for participant in participants.iter() {
            let stable_dt = participant.stable_dt();
            if stable_dt.is_nan() || stable_dt <= 0.0 {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {} reported invalid stable_dt {stable_dt}",
                    participant.id()
                )));
            }
            let ratio = exchange_dt / stable_dt;
            if !ratio.is_finite() {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {} substep ratio is not finite for exchange_dt {exchange_dt} and stable_dt {stable_dt}",
                    participant.id()
                )));
            }
            let scaled = ratio.ceil().max(1.0);
            if scaled > usize::MAX as f64 {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {} needs {scaled} substeps, which exceeds the supported range",
                    participant.id()
                )));
            }
            substep_counts.push(scaled as usize);
        }
        let mut pending: Vec<(String, Vec<f64>)> = Vec::new();
        let mut failure: Option<(String, String)> = None;
        'participants: for (index, participant) in participants.iter_mut().enumerate() {
            let substep_count = substep_counts[index];
            let sub_dt = exchange_dt / substep_count as f64;
            for substep in 0..substep_count {
                let participant_id = participant.id().to_owned();
                let stepped = if substep == 0 {
                    participant.step(sub_dt, &round_inputs)
                } else {
                    participant.substep(sub_dt, &round_inputs)
                };
                match stepped {
                    Ok(outputs) => {
                        for (name, values) in outputs {
                            if exchange_fields.iter().any(|f| f.as_str() == name.as_str()) {
                                upsert_field(&mut pending, name, values);
                            }
                        }
                    }
                    Err(error) => {
                        failure = Some((participant_id, error.to_string()));
                        break 'participants;
                    }
                }
            }
        }
        if let Some((failed_id, message)) = failure {
            let mut restore_failures: Vec<String> = Vec::new();
            for (participant, snapshot) in participants.iter_mut().zip(snapshots.iter()) {
                let restore_id = participant.id().to_owned();
                if let Err(restore_error) = participant.restore_fields(snapshot) {
                    restore_failures.push(format!("{restore_id}: {restore_error}"));
                }
            }
            let message = if restore_failures.is_empty() {
                message
            } else {
                format!(
                    "{message}; rollback also failed for: {}",
                    restore_failures.join(", ")
                )
            };
            return Err(CouplingError::ParticipantFailed {
                participant: failed_id,
                message,
            });
        }
        for (total, count) in substeps_per_participant
            .iter_mut()
            .zip(substep_counts.iter())
        {
            *total += count;
        }
        round_inputs = pending;
        completed += 1;
    }
    Ok(ExchangeReport {
        exchanges: completed,
        substeps_per_participant,
        time: exchange_dt * completed as f64,
    })
}

/// Construction parameters for a [`GridExchangeParticipant`].
///
/// Capacities are heat capacities per unit cell measure in the
/// units of the legacy overlap exchange (J/(m^3 K) in three
/// dimensions; the one-dimensional adapter uses cell width as
/// the cell measure). Conductance is per unit measure
/// (W/(m^3 K)). Both sides' parameters are construction
/// parameters of each adapter: see the adapter documentation
/// for why an adapter needs the partner side to reproduce the
/// legacy simultaneous exchange from the driver's frozen
/// round inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct GridExchangeConfig {
    /// Own cell edges: at least two finite, strictly increasing
    /// entries.
    pub edges: Vec<f64>,
    /// Partner cell edges, on the same coordinate.
    pub partner_edges: Vec<f64>,
    /// Own initial cell temperatures, one per own cell.
    pub temps: Vec<f64>,
    /// Partner temperatures known at construction. The driver
    /// passes an empty exchange slice in the first round of
    /// every `run_exchange` call, so an exact first round
    /// needs this seed (the partner adapter initial temps).
    /// It may be empty only if the first round is allowed to
    /// be diffusion-only. Later rounds use the exchange slice,
    /// and the seed is part of the checkpointed state.
    pub partner_temps: Vec<f64>,
    /// Own explicit-diffusion diffusivity (>= 0).
    pub diffusivity: f64,
    /// Partner diffusivity, used only inside this adapter's
    /// Strang step to advance the simulated partner copy
    /// between the two half exchanges, mirroring the legacy
    /// `advance_to` ordering.
    pub partner_diffusivity: f64,
    /// Own heat capacity per unit measure (> 0).
    pub own_capacity: f64,
    /// Partner heat capacity per unit measure (> 0).
    pub partner_capacity: f64,
    /// Conductance per unit measure (>= 0).
    pub conductance: f64,
}

/// Participant adapter expressing the legacy overlapping-grid
/// heat exchange (`physis_equations::coupling::HeatExchange::overlap`,
/// implemented in `coupling/overlap.rs`) through the general
/// coupling graph.
///
/// # Mapping to the legacy operator
///
/// For one own cell `i` of width `w_i` overlapping partner cells
/// `j` with common measures `m_ij`, the legacy exchange
/// generator (per unit transverse measure in this
/// one-dimensional adapter) is
///
/// ```text
/// dT_i/dt = -(G / (C_i w_i)) * sum_j m_ij (T_i - S_j)
///         = coupling_rate * (remapped_partner_i
///                            - covered_i / w_i * T_i),
/// ```
///
/// where `coupling_rate = G / C_i` for this side, `covered_i =
/// sum_j m_ij`, and `remapped_partner` is
/// [`conservative_remap_1d`] of the partner temps onto the own
/// edges. Under full coverage (`covered_i = w_i`) this is the
/// relaxation `coupling_rate * (remapped_partner_i - T_i)`.
/// The partner side obeys the symmetric equation with
/// `partner_coupling_rate = G / C_partner`.
///
/// `step` does not apply that relaxation by explicit Euler:
/// explicit Euler in the driver Jacobi rounds is only
/// first-order in the exchange step (the partner field is
/// frozen for a whole round while the partner itself also
/// moves), so it cannot reproduce the legacy result to
/// roundoff. Instead, following `overlap.rs`, `step` applies
/// the exact exponential of the pair generator by
/// uniformization (`P = I + A / rate` swept under a Poisson
/// distribution over sweep counts, batching the mean at most
/// 32 and capping total sweeps, as the legacy plan does).
/// The explicit-Euler relaxation above is the first-order
/// expansion of that exponential.
///
/// A step is one Strang interval, mirroring legacy
/// `advance_to`: half an exchange, one explicit no-flux
/// finite-volume diffusion update of size `dt` on each side,
/// then the remaining half exchange. The adapter computes
/// both sides of the pair internally and keeps only its own
/// component; the partner adapter, called by the driver with
/// the same frozen round-start pair, computes the identical
/// pair evolution and keeps the partner component. The pair
/// of adapters therefore reproduces the simultaneous legacy
/// exchange through the Jacobi driver. Exactness needs one
/// substep per exchange round (`exchange_dt` at most
/// `stable_dt` for both sides): with several substeps the
/// frozen partner is stale after the first substep and the
/// adapter can only treat it as the partner state at each
/// substep start.
///
/// The adapter diffusion update is a single explicit
/// finite-volume step, not the legacy `Evolution` integrator;
/// the adoption test therefore isolates the exchange operator
/// with spatially uniform fields, for which every diffusion
/// discretization has zero flux.
///
/// # Fields and checkpointing
///
/// `exchange_id` is the field name this participant offers
/// (its temps, namespaced by the caller, e.g. `left.temps`);
/// `partner_exchange_id` is the field name it consumes.
/// Checkpoint fields are the temps under `exchange_id` plus
/// the partner temps paired with them under `{id}.partner_temps`,
/// which together are the full continuation state. Edges and
/// physical parameters are immutable construction parameters.
#[derive(Debug, Clone)]
pub struct GridExchangeParticipant {
    id: String,
    edges: Vec<f64>,
    temps: Vec<f64>,
    partner_edges: Vec<f64>,
    partner_temps: Vec<f64>,
    diffusivity: f64,
    partner_diffusivity: f64,
    exchange_id: String,
    partner_exchange_id: String,
    own_capacity: f64,
    partner_capacity: f64,
    conductance: f64,
    coupling_rate: f64,
    partner_coupling_rate: f64,
    overlaps: Vec<(usize, usize, f64)>,
    own_cell_capacity: Vec<f64>,
    partner_cell_capacity: Vec<f64>,
    reduced_capacity: f64,
    uniformization_rate: f64,
}

/// One explicit no-flux finite-volume diffusion update.
/// Interior faces use the centre-to-centre distance, as in
/// the module's heat participants; boundary faces are insulating.
fn grid_diffusion_step(temps: &[f64], edges: &[f64], diffusivity: f64, dt: f64) -> Vec<f64> {
    let mut updated = temps.to_vec();
    if diffusivity == 0.0 || dt == 0.0 || temps.len() < 2 {
        return updated;
    }
    for (i, triple) in edges.windows(3).enumerate() {
        let centre_distance = 0.5 * (triple[2] - triple[0]);
        let flux = -diffusivity * (temps[i + 1] - temps[i]) / centre_distance;
        let transferred = dt * flux;
        updated[i] -= transferred / (triple[1] - triple[0]);
        updated[i + 1] += transferred / (triple[2] - triple[1]);
    }
    updated
}

/// Positive-length overlaps between two edge arrays, as
/// `(left cell, right cell, common measure)` triples in sweep order.
fn overlap_spans_1d(left: &[f64], right: &[f64]) -> Vec<(usize, usize, f64)> {
    let mut spans = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i + 1 < left.len() && j + 1 < right.len() {
        let lo = left[i].max(right[j]);
        let hi = left[i + 1].min(right[j + 1]);
        if hi > lo {
            spans.push((i, j, hi - lo));
        }
        if left[i + 1] < right[j + 1] {
            i += 1;
        } else if right[j + 1] < left[i + 1] {
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    spans
}

impl GridExchangeParticipant {
    /// Build an adapter from its construction parameters.
    ///
    /// # Errors
    ///
    /// `CouplingError::InvalidGrid` for invalid edges or domains
    /// with no positive-length overlap (the legacy plan likewise
    /// requires a positive-volume intersection).
    /// `CouplingError::DimensionMismatch` if a temperature vector
    /// does not match its grid (the partner seed may be empty).
    /// `CouplingError::ExchangeFailed` for empty or colliding
    /// field names, non-finite temps, or capacities /
    /// conductance / diffusivities outside the legacy ranges
    /// (positive normal capacities, nonnegative finite
    /// conductance and diffusivities).
    pub fn new(
        id: &str,
        exchange_id: &str,
        partner_exchange_id: &str,
        config: GridExchangeConfig,
    ) -> Result<Self, CouplingError> {
        if id.is_empty() || exchange_id.is_empty() || partner_exchange_id.is_empty() {
            return Err(CouplingError::ExchangeFailed(
                "grid-exchange participant, exchange_id and partner_exchange_id must be non-empty"
                    .to_string(),
            ));
        }
        if exchange_id == partner_exchange_id {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {id} exchange_id and partner_exchange_id coincide ({exchange_id}); exchange fields share one flat namespace"
            )));
        }
        validate_edges("own", &config.edges)?;
        validate_edges("partner", &config.partner_edges)?;
        let own_cells = config.edges.len() - 1;
        if config.temps.len() != own_cells {
            return Err(CouplingError::DimensionMismatch(format!(
                "participant {id} got {} temps for {own_cells} own cells",
                config.temps.len()
            )));
        }
        let partner_cells = config.partner_edges.len() - 1;
        if !config.partner_temps.is_empty() && config.partner_temps.len() != partner_cells {
            return Err(CouplingError::DimensionMismatch(format!(
                "participant {id} got {} partner seed temps for {partner_cells} partner cells",
                config.partner_temps.len()
            )));
        }
        for (label, values) in [
            ("temps", config.temps.as_slice()),
            ("partner seed temps", config.partner_temps.as_slice()),
        ] {
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {id} {label} has a non-finite value at index {index}"
                )));
            }
        }
        let capacities = [config.own_capacity, config.partner_capacity];
        if !capacities.iter().all(|c| c.is_normal() && *c > 0.0) {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {id} capacities must be positive and normal, got {} and {}",
                config.own_capacity, config.partner_capacity
            )));
        }
        if !config.conductance.is_finite() || config.conductance < 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {id} conductance must be nonnegative and finite, got {}",
                config.conductance
            )));
        }
        for (label, value) in [
            ("diffusivity", config.diffusivity),
            ("partner_diffusivity", config.partner_diffusivity),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {id} {label} must be nonnegative and finite, got {value}"
                )));
            }
        }
        let overlaps = overlap_spans_1d(&config.edges, &config.partner_edges);
        if overlaps.is_empty() {
            return Err(CouplingError::InvalidGrid(
                "exchange domains must overlap with positive volume".to_string(),
            ));
        }
        // Legacy covered-fraction rescaling, generalized to
        // nonuniform cells: the largest fraction of any cell
        // covered by the other grid bounds the uniformization
        // diagonal so every sweep weight stays nonnegative.
        let mut covered_own = vec![0.0; own_cells];
        let mut covered_partner = vec![0.0; partner_cells];
        for &(i, j, measure) in &overlaps {
            covered_own[i] += measure;
            covered_partner[j] += measure;
        }
        let covered_fraction = |covered: &[f64], edges: &[f64]| {
            covered
                .iter()
                .zip(edges.windows(2))
                .map(|(c, w)| c / (w[1] - w[0]))
                .fold(0.0_f64, f64::max)
        };
        let fraction = covered_fraction(&covered_own, &config.edges)
            .max(covered_fraction(&covered_partner, &config.partner_edges));
        if !fraction.is_normal() || fraction <= 0.0 {
            return Err(CouplingError::InvalidGrid(format!(
                "participant {id} exchange coverage fraction {fraction} is outside the numerical range"
            )));
        }
        // Mirror the legacy reduced-capacity formula exactly:
        // harmonic capacity formed without the capacity product.
        let (lo, hi) = (
            capacities[0].min(capacities[1]),
            capacities[0].max(capacities[1]),
        );
        let reduced_raw = lo / (1.0 + lo / hi);
        let reduced_capacity = reduced_raw / fraction;
        let uniformization_rate = if config.conductance == 0.0 {
            0.0
        } else {
            config.conductance / reduced_capacity
        };
        if !reduced_capacity.is_normal()
            || !uniformization_rate.is_finite()
            || (config.conductance > 0.0 && uniformization_rate == 0.0)
        {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {id} exchange rate outside numerical range"
            )));
        }
        let own_cell_capacity = config
            .edges
            .windows(2)
            .map(|w| config.own_capacity * (w[1] - w[0]))
            .collect();
        let partner_cell_capacity = config
            .partner_edges
            .windows(2)
            .map(|w| config.partner_capacity * (w[1] - w[0]))
            .collect();
        let coupling_rate = config.conductance / config.own_capacity;
        let partner_coupling_rate = config.conductance / config.partner_capacity;
        Ok(Self {
            id: id.to_string(),
            edges: config.edges,
            temps: config.temps,
            partner_edges: config.partner_edges,
            partner_temps: config.partner_temps,
            diffusivity: config.diffusivity,
            partner_diffusivity: config.partner_diffusivity,
            exchange_id: exchange_id.to_string(),
            partner_exchange_id: partner_exchange_id.to_string(),
            own_capacity: config.own_capacity,
            partner_capacity: config.partner_capacity,
            conductance: config.conductance,
            coupling_rate,
            partner_coupling_rate,
            overlaps,
            own_cell_capacity,
            partner_cell_capacity,
            reduced_capacity,
            uniformization_rate,
        })
    }

    /// Current own cell temperatures.
    pub fn temps(&self) -> &[f64] {
        &self.temps
    }

    /// Own cell edges (immutable).
    pub fn edges(&self) -> &[f64] {
        &self.edges
    }

    /// Partner cell edges (immutable).
    pub fn partner_edges(&self) -> &[f64] {
        &self.partner_edges
    }

    /// Partner temps paired with the current own temps: the
    /// construction seed initially, then the partner state
    /// computed by the latest step (seeded from the latest
    /// supplied exchange field). Part of the checkpoint state.
    pub fn partner_temps(&self) -> &[f64] {
        &self.partner_temps
    }

    /// Own diffusivity.
    pub fn diffusivity(&self) -> f64 {
        self.diffusivity
    }

    /// Field name offered to partners.
    pub fn exchange_id(&self) -> &str {
        &self.exchange_id
    }

    /// Field name consumed from the partner.
    pub fn partner_exchange_id(&self) -> &str {
        &self.partner_exchange_id
    }

    /// Own full-coverage relaxation coefficient
    /// `conductance / own_capacity` (1/s).
    pub fn coupling_rate(&self) -> f64 {
        self.coupling_rate
    }

    /// Partner full-coverage relaxation coefficient
    /// `conductance / partner_capacity` (1/s).
    pub fn partner_coupling_rate(&self) -> f64 {
        self.partner_coupling_rate
    }

    /// Own heat capacity per unit measure.
    pub fn own_capacity(&self) -> f64 {
        self.own_capacity
    }

    /// Partner heat capacity per unit measure.
    pub fn partner_capacity(&self) -> f64 {
        self.partner_capacity
    }

    /// Conductance per unit measure.
    pub fn conductance(&self) -> f64 {
        self.conductance
    }

    fn partner_checkpoint_field(&self) -> String {
        format!("{}.partner_temps", self.id)
    }

    /// One uniformization sweep `P = I + A / rate` applied to
    /// the pair, bookkeeping the same signed heat per overlap on
    /// both sides exactly as the legacy `mix` does.
    fn pair_sweep(&self, own: &[f64], partner: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut heat_own = vec![0.0; own.len()];
        let mut heat_partner = vec![0.0; partner.len()];
        for &(i, j, measure) in &self.overlaps {
            let q = (own[i] - partner[j]) * (self.reduced_capacity * measure);
            heat_own[i] -= q;
            heat_partner[j] += q;
        }
        let mut next_own = own.to_vec();
        let mut next_partner = partner.to_vec();
        for ((value, heat), capacity) in next_own
            .iter_mut()
            .zip(&heat_own)
            .zip(&self.own_cell_capacity)
        {
            *value += heat / capacity;
        }
        for ((value, heat), capacity) in next_partner
            .iter_mut()
            .zip(&heat_partner)
            .zip(&self.partner_cell_capacity)
        {
            *value += heat / capacity;
        }
        (next_own, next_partner)
    }

    /// Exact exponential of the pair exchange generator over
    /// `duration`, by Poisson uniformization in batches of mean
    /// at most 32. Caps total sweeps at the legacy limit of
    /// 16384 term applications.
    fn exchange_exp(
        &self,
        own: &[f64],
        partner: &[f64],
        duration: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), CouplingError> {
        if duration == 0.0 || self.conductance == 0.0 {
            return Ok((own.to_vec(), partner.to_vec()));
        }
        let rate = self.uniformization_rate;
        let mut current_own = own.to_vec();
        let mut current_partner = partner.to_vec();
        let mut remaining = duration;
        let mut sweeps = 0usize;
        while remaining > 0.0 {
            let batch = remaining.min(32.0 / rate);
            let z = rate * batch;
            let mut weight = (-z).exp();
            let mut result_own: Vec<f64> = current_own.iter().map(|v| weight * v).collect();
            let mut result_partner: Vec<f64> = current_partner.iter().map(|v| weight * v).collect();
            let (mut term_own, mut term_partner) = (current_own.clone(), current_partner.clone());
            let mut k = 1usize;
            loop {
                weight *= z / k as f64;
                (term_own, term_partner) = self.pair_sweep(&term_own, &term_partner);
                for (value, term) in result_own.iter_mut().zip(&term_own) {
                    *value += weight * term;
                }
                for (value, term) in result_partner.iter_mut().zip(&term_partner) {
                    *value += weight * term;
                }
                sweeps += 1;
                if sweeps > 16384 {
                    return Err(CouplingError::ExchangeFailed(format!(
                        "participant {} stiff grid exchange exceeded 16384 sweeps, reduce the exchange interval",
                        self.id
                    )));
                }
                if k as f64 > z && weight < f64::EPSILON * 0.01 {
                    break;
                }
                k += 1;
            }
            current_own = result_own;
            current_partner = result_partner;
            if current_own
                .iter()
                .chain(&current_partner)
                .any(|v| !v.is_finite())
            {
                return Err(CouplingError::ExchangeFailed(format!(
                    "participant {} exchange exceeds numerical range",
                    self.id
                )));
            }
            remaining -= batch;
        }
        Ok((current_own, current_partner))
    }
}

impl Participant for GridExchangeParticipant {
    fn id(&self) -> &str {
        &self.id
    }

    fn stable_dt(&self) -> f64 {
        // Each side advances a copy of the other. Heat is conserved only when
        // both take the same substeps, so both use the smaller limit.
        let limit = |edges: &[f64], diffusivity: f64| {
            if diffusivity == 0.0 {
                return f64::INFINITY;
            }
            let min_width = edges
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min);
            min_width * min_width / (2.0 * diffusivity)
        };
        limit(&self.edges, self.diffusivity)
            .min(limit(&self.partner_edges, self.partner_diffusivity))
    }

    // The partner cools or heats during the round too: go on from the copy
    // that the last substep advanced, not from the start of the round.
    fn substep(
        &mut self,
        dt: f64,
        _exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        self.step(dt, &[])
    }

    fn step(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {} step dt must be nonnegative and finite, got {dt}",
                self.id
            )));
        }
        let partner_start = match exchange
            .iter()
            .find(|(name, _)| name == &self.partner_exchange_id)
        {
            Some((_, values)) => {
                let partner_cells = self.partner_edges.len() - 1;
                if values.len() != partner_cells {
                    return Err(CouplingError::DimensionMismatch(format!(
                        "participant {} got {} partner temps for {partner_cells} partner cells",
                        self.id,
                        values.len()
                    )));
                }
                if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                    return Err(CouplingError::ExchangeFailed(format!(
                        "participant {} partner temps have a non-finite value at index {index}",
                        self.id
                    )));
                }
                self.partner_temps = values.clone();
                values.clone()
            }
            None if !self.partner_temps.is_empty() => self.partner_temps.clone(),
            None => {
                // First round with no partner seed: diffusion
                // only, mirroring other participants under the
                // driver's empty first-round slice.
                self.temps = grid_diffusion_step(&self.temps, &self.edges, self.diffusivity, dt);
                return Ok(vec![(self.exchange_id.clone(), self.temps.clone())]);
            }
        };
        let (own_half_1, partner_half_1) =
            self.exchange_exp(&self.temps, &partner_start, 0.5 * dt)?;
        let own_mid = grid_diffusion_step(&own_half_1, &self.edges, self.diffusivity, dt);
        let partner_mid = grid_diffusion_step(
            &partner_half_1,
            &self.partner_edges,
            self.partner_diffusivity,
            dt,
        );
        let (own_done, partner_done) = self.exchange_exp(&own_mid, &partner_mid, 0.5 * dt)?;
        self.temps = own_done;
        // Remember the partner state paired with the new own
        // temps: checkpointed with them, it keeps a restarted
        // call (whose first-round exchange slice is empty)
        // paired with the correct partner snapshot.
        self.partner_temps = partner_done;
        Ok(vec![(self.exchange_id.clone(), self.temps.clone())])
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        vec![
            (self.exchange_id.clone(), self.temps.clone()),
            (self.partner_checkpoint_field(), self.partner_temps.clone()),
        ]
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        let temps = fields
            .iter()
            .find(|(name, _)| name == &self.exchange_id)
            .map(|(_, values)| values.clone())
            .ok_or_else(|| {
                CouplingError::ExchangeFailed(format!(
                    "participant {} missing checkpoint field {}",
                    self.id, self.exchange_id
                ))
            })?;
        let own_cells = self.edges.len() - 1;
        if temps.len() != own_cells {
            return Err(CouplingError::DimensionMismatch(format!(
                "participant {} checkpoint temps have length {} for {own_cells} cells",
                self.id,
                temps.len()
            )));
        }
        if let Some(index) = temps.iter().position(|value| !value.is_finite()) {
            return Err(CouplingError::ExchangeFailed(format!(
                "participant {} checkpoint temps have a non-finite value at index {index}",
                self.id
            )));
        }
        let partner_restored = match fields
            .iter()
            .find(|(name, _)| name == &self.partner_checkpoint_field())
        {
            Some((_, values)) => {
                let partner_cells = self.partner_edges.len() - 1;
                if !values.is_empty() && values.len() != partner_cells {
                    return Err(CouplingError::DimensionMismatch(format!(
                        "participant {} checkpoint partner temps have length {} for {partner_cells} cells",
                        self.id,
                        values.len()
                    )));
                }
                if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                    return Err(CouplingError::ExchangeFailed(format!(
                        "participant {} checkpoint partner temps have a non-finite value at index {index}",
                        self.id
                    )));
                }
                Some(values.clone())
            }
            None => None,
        };
        self.temps = temps;
        if let Some(values) = partner_restored {
            self.partner_temps = values;
        }
        Ok(())
    }
}

#[cfg(test)]
mod grid_exchange_tests {
    use super::*;

    fn config() -> GridExchangeConfig {
        GridExchangeConfig {
            edges: vec![0.0, 0.5, 1.0],
            partner_edges: vec![0.0, 1.0],
            temps: vec![300.0, 310.0],
            partner_temps: vec![290.0],
            diffusivity: 0.02,
            partner_diffusivity: 0.01,
            own_capacity: 1000.0,
            partner_capacity: 2000.0,
            conductance: 1000.0,
        }
    }

    #[test]
    fn stable_dt_is_explicit_diffusion_limit_and_checkpoint_restores_exactly() {
        let mut participant =
            GridExchangeParticipant::new("left", "left.temps", "right.temps", config())
                .expect("adapter must construct");
        assert!((participant.stable_dt() - 0.25 / 0.04).abs() < 1e-15);
        assert!((participant.coupling_rate() - 1.0).abs() < 1e-15);
        assert!((participant.partner_coupling_rate() - 0.5).abs() < 1e-15);
        let snapshot = participant.checkpoint_fields();
        let out = participant
            .step(0.01, &[("right.temps".to_string(), vec![280.0])])
            .expect("step must succeed");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "left.temps");
        assert_ne!(participant.temps(), [300.0, 310.0].as_slice());
        participant
            .restore_fields(&snapshot)
            .expect("restore must succeed");
        assert_eq!(participant.temps(), [300.0, 310.0].as_slice());
        assert_eq!(participant.partner_temps(), [290.0].as_slice());
    }

    #[test]
    fn small_step_matches_relaxation_formula_to_second_order() {
        let mut cfg = config();
        cfg.edges = vec![0.0, 1.0];
        cfg.temps = vec![300.0];
        cfg.partner_temps = vec![290.0];
        let mut participant =
            GridExchangeParticipant::new("left", "left.temps", "right.temps", cfg)
                .expect("adapter must construct");
        participant.step(1e-4, &[]).expect("step must succeed");
        // Explicit relaxation: 300 + (1000/1000) * 1e-4 * (290 - 300) = 299.999.
        let euler = 300.0 - 1e-3;
        assert!(
            (participant.temps()[0] - euler).abs() < 1e-6,
            "{}",
            participant.temps()[0]
        );
    }

    #[test]
    fn constructor_rejects_no_overlap_and_bad_lengths() {
        let mut disjoint = config();
        disjoint.partner_edges = vec![2.0, 3.0];
        assert!(matches!(
            GridExchangeParticipant::new("left", "left.temps", "right.temps", disjoint),
            Err(CouplingError::InvalidGrid(_))
        ));
        let mut bad = config();
        bad.temps = vec![300.0];
        assert!(matches!(
            GridExchangeParticipant::new("left", "left.temps", "right.temps", bad),
            Err(CouplingError::DimensionMismatch(_))
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Toy one-dimensional heat participant on its own grid.
    ///
    /// Each step applies conservative finite-volume diffusion
    /// with no-flux boundaries internally, then relaxes every
    /// cell toward the other participant field (found in the
    /// exchange slice and remapped with conservative_remap_1d)
    /// at a rate proportional to dt. The offered field is the
    /// own temperature field.
    struct HeatBox {
        id: String,
        own_field: String,
        other_field: String,
        edges: Vec<f64>,
        other_edges: Vec<f64>,
        temps: Vec<f64>,
        diffusivity: f64,
        coupling_rate: f64,
        stable_dt_value: f64,
        step_calls: usize,
        reject_dt_above: f64,
    }

    impl HeatBox {
        fn new(
            id: &str,
            other_id: &str,
            edges: Vec<f64>,
            other_edges: Vec<f64>,
            temps: Vec<f64>,
        ) -> Self {
            Self {
                id: id.to_string(),
                own_field: format!("{id}.temp"),
                other_field: format!("{other_id}.temp"),
                edges,
                other_edges,
                temps,
                diffusivity: 0.02,
                coupling_rate: 1.0,
                stable_dt_value: 0.005,
                step_calls: 0,
                reject_dt_above: f64::INFINITY,
            }
        }

        fn step_calls_field(&self) -> String {
            format!("{}.step_calls", self.id)
        }
    }

    impl Participant for HeatBox {
        fn id(&self) -> &str {
            &self.id
        }

        fn stable_dt(&self) -> f64 {
            self.stable_dt_value
        }

        fn step(
            &mut self,
            dt: f64,
            exchange: &[(String, Vec<f64>)],
        ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
            self.step_calls += 1;
            let old = self.temps.clone();
            let mut updated = old.clone();
            for (i, triple) in self.edges.windows(3).enumerate() {
                let centre_distance = 0.5 * (triple[2] - triple[0]);
                let flux = -self.diffusivity * (old[i + 1] - old[i]) / centre_distance;
                let transferred = dt * flux;
                updated[i] -= transferred / (triple[1] - triple[0]);
                updated[i + 1] += transferred / (triple[2] - triple[1]);
            }
            self.temps = updated;
            if let Some((_, other_values)) =
                exchange.iter().find(|(name, _)| name == &self.other_field)
            {
                let remapped = conservative_remap_1d(other_values, &self.other_edges, &self.edges)?;
                let alpha = self.coupling_rate * dt;
                for (temp, target) in self.temps.iter_mut().zip(remapped.iter()) {
                    *temp += alpha * (target - *temp);
                }
            }
            if dt > self.reject_dt_above {
                return Err(CouplingError::ParticipantFailed {
                    participant: self.id.clone(),
                    message: format!("dt {dt} exceeds test limit {}", self.reject_dt_above),
                });
            }
            Ok(vec![(self.own_field.clone(), self.temps.clone())])
        }

        fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
            vec![
                (self.own_field.clone(), self.temps.clone()),
                (self.step_calls_field(), vec![self.step_calls as f64]),
            ]
        }

        fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
            let temps = fields
                .iter()
                .find(|(name, _)| name == &self.own_field)
                .map(|(_, values)| values.clone())
                .ok_or_else(|| {
                    CouplingError::ExchangeFailed(format!(
                        "participant {} missing checkpoint field {}",
                        self.id, self.own_field
                    ))
                })?;
            if temps.len() != self.edges.len() - 1 {
                return Err(CouplingError::DimensionMismatch(format!(
                    "participant {} checkpoint temps have length {} for {} cells",
                    self.id,
                    temps.len(),
                    self.edges.len() - 1
                )));
            }
            if let Some((_, counts)) = fields
                .iter()
                .find(|(name, _)| name == &self.step_calls_field())
            {
                self.step_calls = counts.first().copied().unwrap_or(0.0) as usize;
            }
            self.temps = temps;
            Ok(())
        }
    }

    fn integral(temps: &[f64], edges: &[f64]) -> f64 {
        temps
            .iter()
            .zip(edges.windows(2))
            .map(|(temp, width)| temp * (width[1] - width[0]))
            .sum()
    }

    fn total_heat(a: &HeatBox, b: &HeatBox) -> f64 {
        integral(&a.temps, &a.edges) + integral(&b.temps, &b.edges)
    }

    fn make_pair() -> (HeatBox, HeatBox) {
        let a_edges = vec![0.0, 0.5, 1.0];
        let b_edges = vec![0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let a = HeatBox::new("a", "b", a_edges.clone(), b_edges.clone(), vec![2.0, 0.5]);
        let b = HeatBox::new("b", "a", b_edges, a_edges, vec![0.5, 1.5, 3.0]);
        (a, b)
    }

    fn exchange_fields() -> Vec<String> {
        vec!["a.temp".to_string(), "b.temp".to_string()]
    }

    fn run_pair(exchange_dt: f64, rounds: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut a, mut b) = make_pair();
        {
            let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
            run_exchange(&mut participants, exchange_dt, rounds, &exchange_fields())
                .expect("exchange run must succeed");
        }
        (a.temps.clone(), b.temps.clone())
    }

    fn max_error(a_temps: &[f64], b_temps: &[f64], ref_a: &[f64], ref_b: &[f64]) -> f64 {
        a_temps
            .iter()
            .zip(ref_a.iter())
            .chain(b_temps.iter().zip(ref_b.iter()))
            .map(|(value, reference)| (value - reference).abs())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn heat_is_conserved_over_exchange_rounds() {
        let (mut a, mut b) = make_pair();
        let before = total_heat(&a, &b);
        {
            let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
            run_exchange(&mut participants, 0.01, 40, &exchange_fields())
                .expect("exchange run must succeed");
        }
        let after = total_heat(&a, &b);
        assert!(
            (after - before).abs() < 1e-12,
            "total heat changed from {before} to {after}"
        );
    }

    #[test]
    fn finer_exchange_dt_converges_to_fine_reference() {
        let total_time = 0.4;
        let (ref_a, ref_b) = run_pair(0.0025, 160);
        let (a, b) = run_pair(0.04, 10);
        let coarse = max_error(&a, &b, &ref_a, &ref_b);
        let (a, b) = run_pair(0.02, 20);
        let medium = max_error(&a, &b, &ref_a, &ref_b);
        let (a, b) = run_pair(0.01, 40);
        let fine = max_error(&a, &b, &ref_a, &ref_b);
        assert!(
            coarse > medium && medium > fine,
            "errors must shrink under refinement: coarse {coarse}, medium {medium}, fine {fine} (total time {total_time})"
        );
        assert!(fine < 0.01, "fine error {fine} is too large");
    }

    #[test]
    fn failing_participant_rolls_back_all_participants() {
        let (mut a, mut b) = make_pair();
        b.reject_dt_above = 0.0025;
        let before_a = a.checkpoint_fields();
        let before_b = b.checkpoint_fields();
        let result = {
            let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
            run_exchange(&mut participants, 0.01, 1, &exchange_fields())
        };
        let error = result.expect_err("run_exchange must fail when a participant rejects");
        match error {
            CouplingError::ParticipantFailed {
                participant,
                message,
            } => {
                assert_eq!(participant, "b");
                assert!(
                    message.contains("test limit"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
        assert_eq!(a.checkpoint_fields(), before_a);
        assert_eq!(b.checkpoint_fields(), before_b);
    }

    #[test]
    fn substep_counts_match_ceil_ratio() {
        let (mut a, mut b) = make_pair();
        let exchange_dt = 0.375;
        a.stable_dt_value = exchange_dt / 3.0;
        b.stable_dt_value = exchange_dt / 3.0;
        let report = {
            let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
            run_exchange(&mut participants, exchange_dt, 1, &exchange_fields())
        }
        .expect("exchange run must succeed");
        assert_eq!(a.step_calls, 3);
        assert_eq!(b.step_calls, 3);
        assert_eq!(report.exchanges, 1);
        assert_eq!(report.substeps_per_participant, vec![3, 3]);
        assert!((report.time - exchange_dt).abs() < 1e-15);
    }

    #[test]
    fn invalid_exchange_parameters_are_rejected_before_stepping() {
        let (mut a, mut b) = make_pair();
        for bad_dt in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            let result = {
                let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
                run_exchange(&mut participants, bad_dt, 1, &exchange_fields())
            };
            assert!(
                matches!(result, Err(CouplingError::ExchangeFailed(_))),
                "exchange_dt {bad_dt} must be rejected"
            );
        }
        a.stable_dt_value = 0.0;
        let result = {
            let mut participants: [&mut dyn Participant; 2] = [&mut a, &mut b];
            run_exchange(&mut participants, 0.01, 1, &exchange_fields())
        };
        assert!(matches!(result, Err(CouplingError::ExchangeFailed(_))));
        assert_eq!(a.step_calls, 0);
        assert_eq!(b.step_calls, 0);
    }

    #[test]
    fn remap_constant_field_is_constant() {
        let source_edges = [0.0, 0.2, 0.7, 1.0];
        let target_edges = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let out = conservative_remap_1d(&[2.5, 2.5, 2.5], &source_edges, &target_edges)
            .expect("constant remap must succeed");
        for value in &out {
            assert!((value - 2.5).abs() < 1e-14, "value {value} is not 2.5");
        }
    }

    #[test]
    fn remap_preserves_piecewise_linear_integral() {
        let source_edges = [0.0, 0.25, 0.5, 0.75, 1.0];
        let values = [1.125, 1.375, 1.25, 0.75];
        let target_edges = [0.0, 0.1, 0.45, 0.9, 1.0];
        let out = conservative_remap_1d(&values, &source_edges, &target_edges)
            .expect("remap must succeed");
        let source_integral = integral(&values, &source_edges);
        let target_integral = integral(&out, &target_edges);
        assert!((source_integral - 1.125).abs() < 1e-15);
        assert!(
            (target_integral - source_integral).abs() < 1e-13,
            "integral changed from {source_integral} to {target_integral}"
        );
    }

    #[test]
    fn remap_partial_coverage_preserves_covered_integral() {
        let out = conservative_remap_1d(&[3.0], &[0.0, 1.0], &[-1.0, 0.5, 2.0])
            .expect("partial remap must succeed");
        assert!(
            (out[0] - 1.0).abs() < 1e-15,
            "unexpected first cell {}",
            out[0]
        );
        assert!(
            (out[1] - 1.0).abs() < 1e-15,
            "unexpected second cell {}",
            out[1]
        );
        let covered = integral(&out, &[-1.0, 0.5, 2.0]);
        assert!((covered - 3.0).abs() < 1e-13, "covered integral {covered}");
        let inside = conservative_remap_1d(&[3.0], &[0.0, 1.0], &[0.25, 0.75])
            .expect("interior remap must succeed");
        assert!((inside[0] - 3.0).abs() < 1e-15);
    }

    #[test]
    fn remap_rejects_invalid_grids_and_dimensions() {
        let non_increasing =
            conservative_remap_1d(&[1.0, 2.0, 3.0], &[0.0, 0.5, 0.5, 1.0], &[0.0, 1.0]);
        assert!(matches!(non_increasing, Err(CouplingError::InvalidGrid(_))));
        let decreasing_target = conservative_remap_1d(&[1.0], &[0.0, 1.0], &[0.0, 1.0, 0.5]);
        assert!(matches!(
            decreasing_target,
            Err(CouplingError::InvalidGrid(_))
        ));
        let single_edge = conservative_remap_1d(&[], &[0.0], &[0.0, 1.0]);
        assert!(matches!(single_edge, Err(CouplingError::InvalidGrid(_))));
        let nan_edge = conservative_remap_1d(&[1.0], &[0.0, f64::NAN], &[0.0, 1.0]);
        assert!(matches!(nan_edge, Err(CouplingError::InvalidGrid(_))));
        let mismatch = conservative_remap_1d(&[1.0, 2.0], &[0.0, 0.5, 1.0, 1.5], &[0.0, 1.0]);
        assert!(matches!(mismatch, Err(CouplingError::DimensionMismatch(_))));
    }

    #[test]
    fn coupling_error_display_names_the_failure() {
        assert!(
            CouplingError::DimensionMismatch("size".to_string())
                .to_string()
                .contains("size")
        );
        let failed = CouplingError::ParticipantFailed {
            participant: "b".to_string(),
            message: "boom".to_string(),
        };
        let text = failed.to_string();
        assert!(text.contains("b") && text.contains("boom"));
        assert!(
            CouplingError::ExchangeFailed("dt".to_string())
                .to_string()
                .contains("dt")
        );
        assert!(
            CouplingError::InvalidGrid("edges".to_string())
                .to_string()
                .contains("edges")
        );
    }
}
