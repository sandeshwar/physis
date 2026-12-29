//! Deterministic random number generation shared across Physis crates.
//!
//! [`SimpleRng`] lives here, in the foundational crate, because both
//! `physis-runtime` (sessions and checkpoints) and `physis-equations`
//! (stochastic SDE stepping) need the identical generator type. It was
//! originally defined in `physis-runtime`'s session module and is
//! re-exported there as `physis_runtime::SimpleRng`, so existing callers
//! observe no change. Defining it here breaks a would-be dependency
//! cycle: `physis-runtime` depends on `physis-equations` (its lowering
//! module uses the compiled program type), so `physis-equations` cannot
//! also depend on `physis-runtime`.

/// Seed substituted whenever a zero xorshift state would otherwise occur
/// (the all-zero state is a fixed point of xorshift and must be avoided).
const ZERO_STATE_REMAP: u64 = 0x9E37_79B9_7F4A_7C15;

/// A small deterministic PRNG: xorshift64* (Marsaglia/Vigna).
///
/// The generator state is a single `u64`, which makes snapshots trivial:
/// [`SimpleRng::state`] / [`SimpleRng::from_state`] round-trip the stream
/// position exactly, so a checkpointed `rng_state` resumes the sequence
/// bit-for-bit after a restart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimpleRng(u64);

impl SimpleRng {
    /// Creates a generator from `seed`. A seed of 0 is remapped to
    /// `ZERO_STATE_REMAP` because xorshift cannot start from zero.
    pub fn new(seed: u64) -> Self {
        Self::from_state(seed)
    }

    /// Creates a generator directly from a previously captured
    /// [`state`](Self::state). A state of 0 is remapped the same way as
    /// in [`new`](Self::new), so the generator never sits in the
    /// degenerate all-zero state.
    pub fn from_state(state: u64) -> Self {
        if state == 0 {
            Self(ZERO_STATE_REMAP)
        } else {
            Self(state)
        }
    }

    /// Returns the current raw generator state, suitable for storing in
    /// a checkpoint and later restoring with [`from_state`](Self::from_state).
    pub fn state(&self) -> u64 {
        self.0
    }

    /// Advances the generator and returns the next `u64` (xorshift64*).
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Returns the next random `f64` uniformly distributed in `[0, 1)`,
    /// built from the top 53 bits of [`next_u64`](Self::next_u64) scaled
    /// by 2^-53.
    pub fn next_f64(&mut self) -> f64 {
        const TWO_POW_MINUS_53: f64 = 1.0 / 9_007_199_254_740_992.0;
        (self.next_u64() >> 11) as f64 * TWO_POW_MINUS_53
    }
}
