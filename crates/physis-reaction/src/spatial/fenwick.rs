//! Fenwick (binary indexed) tree over channel propensities.
//!
//! The spatial SSA keeps one propensity per event channel. Selection draws a
//! uniform `u ∈ [0, a₀)` and finds the channel where the cumulative sum first
//! exceeds `u`; a Fenwick tree answers that in `O(log K)` and supports the
//! `O(log K)` pointer updates that follow an event. A linear scan would make
//! the cost `O(K)` per event with `K` proportional to the number of active
//! faces, which is exactly what sparse occupancy is meant to avoid.

/// Cumulative-sum tree with point updates and inverse-cumulative search.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Fenwick {
    tree: Vec<f64>,
    len: usize,
}

impl Fenwick {
    /// An all-zero tree over `len` channels.
    pub(crate) fn new(len: usize) -> Self {
        Self {
            tree: vec![0.0; len + 1],
            len,
        }
    }

    /// Builds the tree from a full propensity vector in `O(len)`.
    pub(crate) fn from_slice(values: &[f64]) -> Self {
        let len = values.len();
        let mut tree = vec![0.0; len + 1];
        tree[1..].copy_from_slice(values);
        for i in 1..=len {
            let parent = i + (i & i.wrapping_neg());
            if parent <= len {
                tree[parent] += tree[i];
            }
        }
        Self { tree, len }
    }

    /// Adds `delta` to channel `index`.
    pub(crate) fn add(&mut self, index: usize, delta: f64) {
        assert!(index < self.len, "channel {index} out of range");
        let mut i = index + 1;
        while i <= self.len {
            self.tree[i] += delta;
            i += i & i.wrapping_neg();
        }
    }

    /// Sum of the tree, i.e. the total propensity.
    pub(crate) fn total(&self) -> f64 {
        self.prefix(self.len)
    }

    /// Sum of channels `0..end`.
    pub(crate) fn prefix(&self, mut end: usize) -> f64 {
        let mut sum = 0.0;
        while end > 0 {
            sum += self.tree[end];
            end &= end - 1;
        }
        sum
    }

    /// Index of the channel whose cumulative interval contains `target`.
    ///
    /// Returns the smallest `i` with `prefix(i + 1) > target`, or `None` when
    /// `target` is at or past the total.
    pub(crate) fn locate(&self, target: f64) -> Option<usize> {
        if self.len == 0 || !(target.is_finite() && target >= 0.0) {
            return None;
        }
        let mut index = 0;
        let mut bit = 1_usize << (usize::BITS - 1 - self.len.leading_zeros());
        let mut remaining = target;
        while bit > 0 {
            let next = index + bit;
            if next <= self.len && self.tree[next] <= remaining {
                index = next;
                remaining -= self.tree[next];
            }
            bit >>= 1;
        }
        (index < self.len).then_some(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_inverts_the_accumulated_sum() {
        let values = [0.0, 2.0, 0.0, 0.5, 3.0, 0.0, 0.25];
        let tree = Fenwick::from_slice(&values);
        let total: f64 = values.iter().sum();
        assert!((tree.total() - total).abs() < 1e-15);
        for (index, value) in values.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let lower = tree.prefix(index);
            assert_eq!(tree.locate(lower + value * 0.5), Some(index));
        }
        assert_eq!(tree.locate(total), None);
        assert_eq!(tree.locate(total * 2.0), None);
    }

    #[test]
    fn incremental_updates_match_a_rebuild() {
        let mut tree = Fenwick::new(9);
        for (index, value) in [1.0, 0.0, 0.5, 2.0, 0.0, 0.0, 3.0, 1.5, 0.25]
            .iter()
            .enumerate()
        {
            tree.add(index, *value);
        }
        assert!((tree.total() - 8.25).abs() < 1e-15);
        tree.add(2, 1.5);
        assert!((tree.total() - 9.75).abs() < 1e-15);
        assert_eq!(tree.locate(0.0), Some(0));
        assert_eq!(tree.locate(1.0), Some(2));
    }

    #[test]
    fn empty_tree_has_no_channels() {
        let tree = Fenwick::new(0);
        assert_eq!(tree.total(), 0.0);
        assert_eq!(tree.locate(0.0), None);
    }

    #[test]
    fn locate_handles_power_of_two_lengths() {
        let zero = Fenwick::from_slice(&[0.0]);
        assert_eq!(zero.locate(0.0), None);

        let two = Fenwick::from_slice(&[2.0, 3.0]);
        assert_eq!(two.locate(0.0), Some(0));
        assert_eq!(two.locate(2.0), Some(1));
        assert_eq!(two.locate(5.0), None);
        assert_eq!(two.locate(10.0), None);

        let values = [0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0];
        let eight = Fenwick::from_slice(&values);
        assert_eq!(eight.locate(3.0), Some(7));
        assert_eq!(eight.locate(7.0), None);
    }
}
