//! Compensated summation for conservation ledgers.
//!
//! Drift is the difference between two large numbers that should cancel to
//! machine precision. Plain `f64` accumulation loses the small increments once
//! the running total grows large, which would make the drift number meaningless.
//! [`KahanSum`] carries the rounding error in a compensation term so that the
//! reported residual is limited by the conditioning of the problem rather than
//! by the order of the summation.

/// Kahan–Babuska compensated summation over `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KahanSum {
    total: f64,
    compensation: f64,
}

impl KahanSum {
    /// An empty sum.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one term.
    pub fn add(&mut self, value: f64) {
        let compensated = value - self.compensation;
        let total = self.total + compensated;
        self.compensation = (total - self.total) - compensated;
        self.total = total;
    }

    /// Sums an iterator of terms.
    pub fn sum_of(terms: impl IntoIterator<Item = f64>) -> f64 {
        let mut sum = Self::new();
        for term in terms {
            sum.add(term);
        }
        sum.value()
    }

    /// The accumulated total.
    pub fn value(&self) -> f64 {
        self.total
    }

    /// Clears the accumulator.
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::KahanSum;

    #[test]
    fn compensated_sum_keeps_tiny_increments() {
        let mut naive = 1.0e16;
        let mut exact = KahanSum::new();
        exact.add(1.0e16);
        for _ in 0..10_000 {
            naive += 1.0;
            exact.add(1.0);
        }
        assert_eq!(naive, 1.0e16);
        assert_eq!(exact.value(), 1.0e16 + 10_000.0);
    }

    #[test]
    fn reset_starts_a_fresh_sum() {
        let mut sum = KahanSum::new();
        sum.add(3.0);
        sum.reset();
        sum.add(2.0);
        assert_eq!(sum.value(), 2.0);
    }
}
