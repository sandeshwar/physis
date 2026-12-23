//! Host-side conservation audit.
//!
//! The conserved quantity of the five-point stencil is the sum of the field over
//! the interior cells, and it is only *mathematically* conserved when the halo is
//! reflective. Auditing that sum at bucket boundaries turns "the scheme should
//! conserve mass" into a measured drift number: everything that moves the total is
//! arithmetic error, because no physical flux leaves a closed domain.
//!
//! The accumulation is done on the host in `f64` with Neumaier compensation, so
//! the audit itself does not hide the drift it is trying to measure.

use crate::device::GpuError;
use crate::stencil::Grid;

/// Report produced by a bucketed conservation audit.
#[derive(Debug, Clone)]
pub struct DriftReport {
    /// Steps actually advanced.
    pub steps: u32,
    /// Steps between readbacks.
    pub bucket_steps: u32,
    /// Conserved quantity at the start.
    pub initial: f64,
    /// Conserved quantity after the last step.
    pub final_total: f64,
    /// Conserved quantity at every bucket boundary, oldest first.
    pub totals: Vec<f64>,
    /// Largest absolute deviation of a bucket total from `initial`.
    pub max_abs_deviation: f64,
    /// `max_abs_deviation` relative to `|initial|`.
    pub relative_drift: f64,
}

impl DriftReport {
    /// Number of readbacks that were taken.
    #[must_use]
    pub fn buckets(&self) -> usize {
        self.totals.len()
    }
}

/// A solver the audit can step and read back.
pub(crate) trait AuditedStencil {
    /// Advances the solver by `steps` iterations.
    fn audit_step(&mut self, steps: u32) -> Result<(), GpuError>;
    /// Reads the field back as `f64` values.
    fn audit_field(&self) -> Result<Vec<f64>, GpuError>;
}

/// Runs `steps` of a solver in fixed buckets, reading back at every boundary and
/// accumulating the conserved quantity in `f64` on the host.
pub(crate) fn run_audit<S: AuditedStencil>(
    solver: &mut S,
    grid: Grid,
    steps: u32,
    bucket_steps: u32,
) -> Result<DriftReport, GpuError> {
    if bucket_steps == 0 {
        return Err(GpuError::InvalidConfig(
            "audit bucket size must be at least one step".to_owned(),
        ));
    }

    let initial = conserved_mass(&solver.audit_field()?, grid);
    let mut totals = Vec::new();
    let mut done = 0;
    while done < steps {
        let chunk = bucket_steps.min(steps - done);
        solver.audit_step(chunk)?;
        done += chunk;
        totals.push(conserved_mass(&solver.audit_field()?, grid));
    }

    let max_abs_deviation = totals
        .iter()
        .map(|total| (total - initial).abs())
        .fold(0.0_f64, f64::max);
    let relative_drift = if initial.abs() > 0.0 {
        max_abs_deviation / initial.abs()
    } else {
        f64::INFINITY
    };
    let final_total = totals.last().copied().unwrap_or(initial);

    Ok(DriftReport {
        steps,
        bucket_steps,
        initial,
        final_total,
        totals,
        max_abs_deviation,
        relative_drift,
    })
}

/// Sum of a haloed field over its interior cells, in compensated `f64`.
#[must_use]
pub fn conserved_mass(field: &[f64], grid: Grid) -> f64 {
    assert_eq!(field.len(), grid.len(), "field length must match grid");
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let value = field[grid.index(x, y)];
            let total = sum + value;
            compensation += if sum.abs() >= value.abs() {
                (sum - total) + value
            } else {
                (value - total) + sum
            };
            sum = total;
        }
    }
    sum + compensation
}
