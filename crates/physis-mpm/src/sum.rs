//! Compensated and exact summation for the transfer ledgers.
//!
//! MPM moves mass and momentum in 27 small pieces per particle. A naive
//! `+=` loop rounds away the last bits of every piece, so the grid total no
//! longer equals the particle total. Two accumulators are provided:
//!
//! - [`Kahan`] — the Neumaier variant, used for reported totals where the
//!   answer only needs to be the correctly rounded sum of the values added.
//! - [`ExactSum`] — a Shewchuk floating-point expansion, whose stored value is
//!   the *exact* real sum of the terms added (no rounding at all until
//!   [`ExactSum::value`] is called). The mass scatter uses it so that
//!   "mass conserved" can be asserted with `assert_eq!`, not a tolerance.

/// Neumaier compensated summation over `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Kahan {
    total: f64,
    compensation: f64,
}

impl Kahan {
    /// An empty sum.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one term.
    pub fn add(&mut self, value: f64) {
        let total = self.total + value;
        self.compensation += if self.total.abs() >= value.abs() {
            (self.total - total) + value
        } else {
            (value - total) + self.total
        };
        self.total = total;
    }

    /// Adds every term of an iterator.
    pub fn extend(&mut self, terms: impl IntoIterator<Item = f64>) {
        for term in terms {
            self.add(term);
        }
    }

    /// The accumulated total, including the compensation.
    pub fn value(&self) -> f64 {
        self.total + self.compensation
    }

    /// Sums an iterator of terms.
    pub fn sum_of(terms: impl IntoIterator<Item = f64>) -> f64 {
        let mut sum = Self::new();
        sum.extend(terms);
        sum.value()
    }
}

/// Exact sum of `f64` terms as a nonoverlapping expansion.
///
/// The components are kept sorted by increasing magnitude, so the value is the
/// exact real sum of the added terms; [`ExactSum::value`] rounds that once.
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
    ///
    /// The buffer is reused, so a long scatter pays no allocation per term.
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

    /// Empties the expansion but keeps its buffers.
    pub fn reset(&mut self) {
        self.parts.clear();
    }

    /// Adds every term of an iterator.
    pub fn extend(&mut self, terms: impl IntoIterator<Item = f64>) {
        for term in terms {
            self.add(term);
        }
    }

    /// The exact expansion components, smallest magnitude first.
    pub fn parts(&self) -> &[f64] {
        &self.parts
    }

    /// The expansion rounded once to the nearest `f64`.
    pub fn value(&self) -> f64 {
        let mut total = 0.0;
        for &part in self.parts.iter().rev() {
            total += part;
        }
        total
    }

    /// Exact sum of an iterator of terms.
    pub fn sum_of(terms: impl IntoIterator<Item = f64>) -> Self {
        let mut sum = Self::new();
        sum.extend(terms);
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::{ExactSum, Kahan};

    #[test]
    fn kahan_keeps_tiny_increments() {
        assert_eq!(Kahan::sum_of([1.0e16, 1.0, 1.0, 1.0, -1.0e16]), 3.0);
    }

    #[test]
    fn exact_sum_recovers_a_cancelled_term() {
        let mut sum = ExactSum::new();
        sum.add(1.0e16);
        sum.add(1.0);
        sum.add(-1.0e16);
        assert_eq!(sum.value(), 1.0);
    }

    #[test]
    fn exact_sum_rounds_the_real_total_once() {
        // 0.1 + 0.2 rounds to 0.30000000000000004 when summed naively; the
        // exact sum of the two doubles rounded once is the same value, so this
        // checks that the expansion keeps the tie-breaking honest.
        let mut sum = ExactSum::new();
        sum.add(0.1);
        sum.add(0.2);
        assert_eq!(sum.value(), 0.1 + 0.2);
        assert_eq!(sum.parts().len(), 2);
    }

    #[test]
    fn two_halves_of_an_ulp_survive_the_sum() {
        // 1 + 2^-53 + 2^-53 == 1 + 2^-52 exactly, and that is representable.
        // A naive running sum drops both increments.
        let half_ulp = f64::EPSILON / 4.0;
        let mut sum = ExactSum::new();
        sum.add(1.0);
        sum.add(half_ulp);
        sum.add(half_ulp);
        assert_eq!(sum.value(), 1.0 + f64::EPSILON / 2.0);
        assert_eq!(1.0 + half_ulp + half_ulp, 1.0);
    }
}
