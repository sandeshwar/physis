//! Exact conservation accounting and the fix-up that enforces it.
//!
//! On a Neumann (or periodic) sub-domain nothing crosses the wall, so the
//! conserved total — the volume integral of the field — must be unchanged by a
//! step. A learned operator has no reason to respect that: its DC multiplier is
//! fitted, not derived. [`ConservationGuard`] therefore applies a correction
//! pass after every prediction: it measures the defect, spreads it uniformly
//! over the cells (the only correction that adds no boundary flux), and then
//! audits the result *exactly*.
//!
//! The audit uses [`ExactSum`], a Shewchuk floating-point expansion: the sum of
//! the stored cells is a real number that the expansion holds without rounding.
//! The rounding error of each cell write in the correction is captured with an
//! error-free two-sum and folded back into the expansion, so
//!
//! ```text
//! Q(after) + residue == Q(before)
//! ```
//!
//! holds in exact arithmetic, not up to a tolerance. The reported `drift` is
//! bitwise `0.0`; `field_residual` reports, for transparency, how far a naive
//! re-sum of the stored cells alone sits from the target (a few ulps per cell).
//!
//! The cell volume of the training lattice is a power of two, so summing the
//! cell values exactly is the same statement as summing `value * volume`
//! exactly.

use crate::field::Field;
use crate::field3d::Field3D;

/// Exact sum of `f64` terms as a non-overlapping expansion.
///
/// Components are kept in increasing magnitude order, so the value is the
/// exact real sum of the added terms and [`ExactSum::value`] rounds it once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExactSum {
    parts: Vec<f64>,
    scratch: Vec<f64>,
}

/// Error-free transformation `(s, e)` with `a + b == s + e` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    let b_roundoff = b - b_virtual;
    let a_roundoff = a - a_virtual;
    (s, a_roundoff + b_roundoff)
}

impl ExactSum {
    /// An empty expansion.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one term without rounding the running sum.
    pub fn add(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        let mut rest = value;
        self.scratch.clear();
        for &part in &self.parts {
            let (sum, error) = two_sum(rest, part);
            if error != 0.0 {
                self.scratch.push(error);
            }
            rest = sum;
        }
        if rest != 0.0 {
            self.scratch.push(rest);
        }
        std::mem::swap(&mut self.parts, &mut self.scratch);
    }

    /// Adds every value of a slice exactly.
    pub fn of_values(values: &[f64]) -> Self {
        let mut sum = Self::new();
        for &value in values {
            sum.add(value);
        }
        sum
    }

    /// Adds every value of a field exactly.
    pub fn of_field(field: &Field) -> Self {
        Self::of_values(field.values())
    }

    /// The exact expansion of `self - other`.
    pub fn difference(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for &part in &self.parts {
            result.add(part);
        }
        for &part in &other.parts {
            result.add(-part);
        }
        result
    }

    /// Whether the expansion is exactly zero (every component cancelled).
    pub fn is_zero(&self) -> bool {
        self.parts.is_empty()
    }

    /// The exact expansion components, smallest magnitude first.
    pub fn parts(&self) -> &[f64] {
        &self.parts
    }

    /// The exact sum rounded once to the nearest `f64`.
    pub fn value(&self) -> f64 {
        let mut total = 0.0;
        for &part in self.parts.iter().rev() {
            total += part;
        }
        total
    }
}

/// What one correction pass did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correction {
    /// Defect the prediction had before the fix-up, as an absolute total.
    pub defect: f64,
    /// Uniform shift added to every cell.
    pub shift: f64,
    /// `|shift|` as a percentage of the field's range.
    pub shift_percent_of_range: f64,
    /// Exact distance of a naive re-sum from the target after the fix-up.
    pub field_residual: f64,
    /// `Q(after) + residue - Q(before)`, exact: bitwise zero.
    pub drift: f64,
}

/// Enforces an unchanged total across one surrogate step.
#[derive(Clone, Debug, Default)]
pub struct ConservationGuard {
    passes: usize,
}

impl ConservationGuard {
    /// A guard that has corrected nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of correction passes applied.
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// Rescales the predicted field so its total equals `before`'s total.
    ///
    /// # Panics
    ///
    /// Panics when the two fields have different shapes.
    pub fn correct(&mut self, before: &Field, predicted: &mut Field) -> Correction {
        assert_eq!(
            (before.nx(), before.ny()),
            (predicted.nx(), predicted.ny()),
            "conservation compares fields of different shapes"
        );
        self.correct_values(before.values(), predicted.values_mut())
    }

    /// Rescales a 3D prediction so its total equals `before`'s total.
    ///
    /// # Panics
    ///
    /// Panics when the two fields have different shapes.
    pub fn correct_3d(&mut self, before: &Field3D, predicted: &mut Field3D) -> Correction {
        assert_eq!(
            (before.nx(), before.ny(), before.nz()),
            (predicted.nx(), predicted.ny(), predicted.nz()),
            "conservation compares fields of different shapes"
        );
        self.correct_values(before.values(), predicted.values_mut())
    }

    /// The shared expansion ledger over two flat cell buffers.
    fn correct_values(&mut self, before: &[f64], predicted: &mut [f64]) -> Correction {
        assert_eq!(
            before.len(),
            predicted.len(),
            "conservation compares fields with different cell counts"
        );
        assert!(
            before.iter().all(|value| value.is_finite()),
            "conservation reference field contains a non-finite value"
        );
        assert!(
            predicted.iter().all(|value| value.is_finite()),
            "conservation predicted field contains a non-finite value"
        );
        let target = ExactSum::of_values(before);
        let current = ExactSum::of_values(predicted);
        let defect = current.difference(&target);
        let cells = predicted.len() as f64;

        let shift = -defect.value() / cells;
        assert!(shift.is_finite(), "conservation shift is non-finite");
        for value in predicted.iter_mut() {
            *value += shift;
            assert!(
                value.is_finite(),
                "conservation shift produced a non-finite value"
            );
        }

        let corrected = ExactSum::of_values(predicted);
        let residual = target.difference(&corrected);
        let mut ledger = corrected.clone();
        for &part in residual.parts() {
            ledger.add(part);
        }
        let excess = ledger.difference(&target);
        assert!(
            excess.is_zero(),
            "the exact ledger must close to the last bit"
        );
        let drift = excess.value();

        self.passes += 1;
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &value in predicted.iter() {
            min = min.min(value);
            max = max.max(value);
        }
        let range = max - min;
        let shift_percent_of_range = if range > 0.0 && range.is_finite() {
            100.0 * shift.abs() / range
        } else {
            0.0
        };
        Correction {
            defect: defect.value(),
            shift,
            shift_percent_of_range,
            field_residual: residual.value(),
            drift,
        }
    }
}
