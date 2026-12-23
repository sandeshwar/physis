//! A small seeded PRNG: xoshiro256\*\* (Blackman & Vigna, 2018) through SplitMix64.
//!
//! Every operation is `u64` integer arithmetic or an exact IEEE-754 conversion,
//! so a seed produces the same stream on every platform, endianness and
//! optimisation level. There is deliberately no `rand` dependency: the
//! stochastic solvers must be reproducible bit for bit in tests and in replay.
//!
//! The generator has a `2²⁵⁶ − 1` period, passes the usual BigCrush-style
//! batteries, and is fast: four 64-bit words of state, about five ALU ops per
//! output. It is *not* cryptographically secure. The golden-vector test pins the
//! stream against an independent implementation of the reference algorithm.

/// SplitMix64, used only to expand a single seed into the generator state.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seeded xoshiro256\*\* generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Creates a generator from a single 64-bit seed.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0_u64; 4];
        for word in &mut state {
            *word = splitmix64(&mut sm);
        }
        Self::from_state(state)
    }

    /// Creates a generator from an explicit 256-bit state.
    ///
    /// The all-zero state is not reachable from [`Self::from_seed`] and would
    /// make the generator produce zeros forever, so it is replaced.
    #[must_use]
    pub fn from_state(state: [u64; 4]) -> Self {
        if state == [0; 4] {
            return Self {
                state: [1, 0, 0, 0],
            };
        }
        Self { state }
    }

    /// The current 256-bit state, for checkpointing or replay.
    #[must_use]
    pub fn state(&self) -> [u64; 4] {
        self.state
    }

    /// Next 64 uniformly distributed bits.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0, 1)` with 53 bits of resolution.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / (1_u64 << 53) as f64;
        (self.next_u64() >> 11) as f64 * SCALE
    }

    /// Uniform integer in `[0, n)`, unbiased by rejection.
    ///
    /// # Panics
    ///
    /// Panics if `n` is zero.
    pub fn next_below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "next_below requires n > 0");
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return x % n;
            }
        }
    }

    /// Standard normal deviate by the Box–Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = (1.0 - self.next_f64()).max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First outputs of xoshiro256** for state `[1, 2, 3, 4]`, produced by an
    /// independent implementation of the published reference algorithm.
    const GOLDEN: [u64; 8] = [
        11520,
        0,
        1_509_978_240,
        1_215_971_899_390_074_240,
        1_216_172_134_540_287_360,
        607_988_272_756_665_600,
        16_172_922_978_634_559_625,
        8_476_171_486_693_032_832,
    ];

    #[test]
    fn matches_reference_algorithm_on_a_fixed_state() {
        let mut rng = Rng::from_state([1, 2, 3, 4]);
        let mut got = [0_u64; 8];
        for word in &mut got {
            *word = rng.next_u64();
        }
        assert_eq!(
            got, GOLDEN,
            "xoshiro256** stream diverges from the reference"
        );
    }

    #[test]
    fn seed_is_reproducible_and_seeds_differ() {
        let mut a = Rng::from_seed(42);
        let mut b = Rng::from_seed(42);
        let mut c = Rng::from_seed(43);
        let (mut same, mut different) = (true, false);
        for _ in 0..64 {
            let (x, y, z) = (a.next_u64(), b.next_u64(), c.next_u64());
            same &= x == y;
            different |= x != z;
        }
        assert!(same && different);
        assert_eq!(Rng::from_seed(0).state(), Rng::from_seed(0).state());
        assert_ne!(Rng::from_state([0; 4]).state(), [0; 4]);
    }

    #[test]
    fn uniform_f64_is_in_unit_interval_with_expected_mean() {
        let mut rng = Rng::from_seed(7);
        let n = 200_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x), "x={x} outside [0,1)");
            sum += x;
        }
        let mean = sum / f64::from(n);
        // Standard error of the mean is 1/sqrt(12n) ≈ 6.5e-4.
        assert!((mean - 0.5).abs() < 0.005, "mean={mean}");
    }

    #[test]
    fn normal_has_unit_variance() {
        let mut rng = Rng::from_seed(11);
        let n = 100_000;
        let (mut sum, mut sq) = (0.0, 0.0);
        for _ in 0..n {
            let x = rng.next_normal();
            sum += x;
            sq += x * x;
        }
        let mean = sum / f64::from(n);
        let var = sq / f64::from(n) - mean * mean;
        assert!(mean.abs() < 0.02, "mean={mean}");
        assert!((var - 1.0).abs() < 0.03, "variance={var}");
    }
}
