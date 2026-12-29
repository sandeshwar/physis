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
    /// its own subcycling. Must be positive and finite whenever
    /// run_exchange is about to step the participant; other
    /// values abort the round before any step in that round with
    /// CouplingError::ExchangeFailed.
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
/// not positive and finite (detected before any participant is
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
            if !stable_dt.is_finite() || stable_dt <= 0.0 {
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
            let scaled = ratio.ceil();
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
            for _substep in 0..substep_count {
                let participant_id = participant.id().to_owned();
                match participant.step(sub_dt, &round_inputs) {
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
