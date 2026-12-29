//! Minimal two-dimensional SPH density summation and heat diffusion.
//!
//! Particles are fixed in place: this module has no advection, pressure
//! force, or neighbor search structure. It provides the cubic-spline
//! (M4) kernel, an O(n^2) density summation, and a pairwise heat
//! exchange step whose total heat is conserved by antisymmetry.
//!
//! # Kernel
//!
//! With q = r / h, the 2D kernel is
//!
//! W(r, h) = (sigma_2d / h^2) f(q), sigma_2d = 10 / (7 pi), where
//!
//! f(q) = 1 - (3/2) q^2 + (3/4) q^3   for 0 <= q < 1
//!      = (2 - q)^3 / 4               for 1 <= q < 2
//!      = 0                           for q >= 2
//!
//! The support radius is 2h and W(0, h) = sigma_2d / h^2. This
//! normalization integrates to one over the plane:
//! 2 pi * integral_0^(2h) W(r, h) r dr = 1, which the tests verify
//! numerically.
//!
//! # Heat diffusion scheme
//!
//! All particles share one uniform mass m. For a pair at distance
//! r_ij define the symmetric nonnegative weight
//!
//! w_ij = m * (-dW/dr_ij) >= 0,
//!
//! which depends only on the pair distance, hence w_ij = w_ji. One
//! explicit step applies, from the old temperatures only,
//!
//! dT_i = dt * kappa * sum_j w_ij (T_j - T_i),   T_i <- T_i + dT_i.
//!
//! This is a deliberately simpler, defensible variant of the standard
//! SPH diffusion form: the usual symmetric factor involving
//! 1 / (rho_i + rho_j) and a directional kernel derivative is folded
//! into the effective coefficient kappa. What is retained exactly is
//! the property the conservation audit relies on: each pair exchange
//! dt * kappa * w_ij * (T_j - T_i) is added to one particle and the
//! identical quantity is subtracted from the other, so sum_i m T_i
//! is unchanged in exact arithmetic for any kappa, any kernel value,
//! and any particle configuration. Remaining drift in floating point
//! is rounding only.
//!
//! Stability is the caller responsibility, as with any explicit Euler
//! step: keep dt * kappa * m * sum_j (-dW/dr_ij) of order one or
//! smaller for every particle so each update stays a damped average
//! of its neighborhood. No substepping is done internally.
//!
//! Complexity is O(n^2) per density summation and per step.

use std::fmt;

/// Normalization constant sigma_2d = 10 / (7 pi) of the 2D kernel.
pub const SIGMA_2D: f64 = 10.0 / (7.0 * std::f64::consts::PI);

fn shape(q: f64) -> f64 {
    if q < 1.0 {
        1.0 - 1.5 * q * q + 0.75 * q * q * q
    } else if q < 2.0 {
        let u = 2.0 - q;
        u * u * u / 4.0
    } else {
        0.0
    }
}

fn neg_shape_deriv(q: f64) -> f64 {
    // -f'(q): 3q - (9/4) q^2 on [0, 1) and (3/4) (2 - q)^2 on [1, 2).
    // Both pieces equal 3/4 at q = 1, so the factor is continuous there.
    if q < 1.0 {
        3.0 * q - 2.25 * q * q
    } else if q < 2.0 {
        let u = 2.0 - q;
        0.75 * u * u
    } else {
        0.0
    }
}

/// Cubic-spline (M4) kernel W(r, h) in 2D, normalized so its integral
/// over the plane is one. The support is r < 2h and W(0, h) equals
/// SIGMA_2D / h^2.
///
/// Returns 0.0 for negative or non-finite r and for non-positive or
/// non-finite h, rather than panicking on invalid input.
pub fn cubic_spline_kernel(r: f64, h: f64) -> f64 {
    if !r.is_finite() || !h.is_finite() || h <= 0.0 || r < 0.0 {
        return 0.0;
    }
    SIGMA_2D / (h * h) * shape(r / h)
}

/// Gradient magnitude factor -dW/dr at pair distance r, always
/// nonnegative for valid input. This is the weight used by the heat
/// exchange in Sph2d::step: at r = 0 and at r >= 2h it is zero.
///
/// Returns 0.0 for negative or non-finite r and for non-positive or
/// non-finite h, rather than panicking on invalid input.
pub fn cubic_spline_grad_factor(r: f64, h: f64) -> f64 {
    if !r.is_finite() || !h.is_finite() || h <= 0.0 || r < 0.0 {
        return 0.0;
    }
    SIGMA_2D / (h * h * h) * neg_shape_deriv(r / h)
}

/// Why an Sph2d could not be constructed.
#[derive(Clone, Debug, PartialEq)]
pub enum SphError {
    /// Positions and temperatures have different lengths.
    DimensionMismatch {
        /// Number of supplied positions.
        positions: usize,
        /// Number of supplied temperatures.
        temperatures: usize,
    },
    /// A scalar parameter or a supplied value is not usable.
    InvalidParameter {
        /// Name of the offending parameter: mass, h, kappa, positions,
        /// or temp.
        parameter: &'static str,
        /// The offending value.
        value: f64,
    },
}

impl fmt::Display for SphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SphError::DimensionMismatch {
                positions,
                temperatures,
            } => write!(
                f,
                "positions/temperatures length mismatch: {positions} positions vs {temperatures} temperatures"
            ),
            SphError::InvalidParameter { parameter, value } => {
                write!(f, "invalid parameter {parameter}: {value}")
            }
        }
    }
}

impl std::error::Error for SphError {}

/// Fixed particles in 2D with a scalar temperature each, one uniform
/// mass, a kernel smoothing length h, and a diffusion coefficient
/// kappa for the pairwise heat exchange described in the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct Sph2d {
    /// Particle positions, one [x, y] pair per particle.
    pub positions: Vec<[f64; 2]>,
    /// Particle temperatures, aligned with positions.
    pub temp: Vec<f64>,
    /// Uniform particle mass m; must be positive and finite.
    pub mass: f64,
    /// Kernel smoothing length h; support radius is 2h.
    pub h: f64,
    /// Effective diffusion coefficient kappa; zero disables exchange.
    pub kappa: f64,
}

impl Sph2d {
    /// Builds a particle set.
    ///
    /// # Errors
    ///
    /// Returns SphError::DimensionMismatch when positions and temp
    /// differ in length, and SphError::InvalidParameter when mass or
    /// h is not positive and finite, kappa is negative or non-finite,
    /// or any position coordinate or temperature is non-finite.
    pub fn new(
        positions: Vec<[f64; 2]>,
        temp: Vec<f64>,
        mass: f64,
        h: f64,
        kappa: f64,
    ) -> Result<Self, SphError> {
        if positions.len() != temp.len() {
            return Err(SphError::DimensionMismatch {
                positions: positions.len(),
                temperatures: temp.len(),
            });
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err(SphError::InvalidParameter {
                parameter: "mass",
                value: mass,
            });
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(SphError::InvalidParameter {
                parameter: "h",
                value: h,
            });
        }
        if !kappa.is_finite() || kappa < 0.0 {
            return Err(SphError::InvalidParameter {
                parameter: "kappa",
                value: kappa,
            });
        }
        for position in &positions {
            for coordinate in position {
                if !coordinate.is_finite() {
                    return Err(SphError::InvalidParameter {
                        parameter: "positions",
                        value: *coordinate,
                    });
                }
            }
        }
        for temperature in &temp {
            if !temperature.is_finite() {
                return Err(SphError::InvalidParameter {
                    parameter: "temp",
                    value: *temperature,
                });
            }
        }
        Ok(Self {
            positions,
            temp,
            mass,
            h,
            kappa,
        })
    }

    /// Number of particles.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether there are no particles.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Temperatures aligned with the particle positions.
    pub fn temperatures(&self) -> &[f64] {
        &self.temp
    }

    /// Density summation rho_i = sum_j m W(|p_i - p_j|, h), including
    /// the self term j = i. O(n^2); particles at distance >= 2h
    /// contribute exactly zero.
    pub fn density_summation(&self) -> Vec<f64> {
        let n = self.positions.len();
        let mut rho = vec![0.0; n];
        for (i, rho_i) in rho.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in 0..n {
                let dx = self.positions[i][0] - self.positions[j][0];
                let dy = self.positions[i][1] - self.positions[j][1];
                let r = (dx * dx + dy * dy).sqrt();
                sum += self.mass * cubic_spline_kernel(r, self.h);
            }
            *rho_i = sum;
        }
        rho
    }

    /// Advances the temperatures by one explicit pairwise heat
    /// exchange step of size dt, using only the old temperatures to
    /// form every exchange (deltas are accumulated first, then
    /// applied). Pairs at distance >= 2h, and coincident pairs, do
    /// not exchange. Non-positive or non-finite dt is a no-op.
    /// O(n^2).
    pub fn step(&mut self, dt: f64) {
        if !dt.is_finite()
            || dt <= 0.0
            || !self.kappa.is_finite()
            || self.kappa <= 0.0
            || !self.mass.is_finite()
            || self.mass == 0.0
        {
            return;
        }
        let n = self.positions.len().min(self.temp.len());
        if n < 2 {
            return;
        }
        let coeff = dt * self.kappa * self.mass;
        if !coeff.is_finite() || coeff == 0.0 {
            return;
        }
        let cutoff = 2.0 * self.h;
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return;
        }
        let cutoff_sq = cutoff * cutoff;
        let mut deltas = vec![0.0; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = self.positions[i][0] - self.positions[j][0];
                let dy = self.positions[i][1] - self.positions[j][1];
                let r_sq = dx * dx + dy * dy;
                if r_sq == 0.0 || r_sq >= cutoff_sq {
                    continue;
                }
                let w = cubic_spline_grad_factor(r_sq.sqrt(), self.h);
                if w == 0.0 {
                    continue;
                }
                let exchange = coeff * w * (self.temp[j] - self.temp[i]);
                deltas[i] += exchange;
                deltas[j] -= exchange;
            }
        }
        for (slot, delta) in self.temp.iter_mut().zip(deltas.iter()) {
            *slot += *delta;
        }
    }

    /// Total heat sum_i m T_i. Conserved by step up to rounding.
    pub fn total_heat(&self) -> f64 {
        self.mass * self.temp.iter().sum::<f64>()
    }

    /// Mean temperature, or 0.0 for an empty particle set.
    pub fn mean_temperature(&self) -> f64 {
        if self.temp.is_empty() {
            0.0
        } else {
            self.temp.iter().sum::<f64>() / self.temp.len() as f64
        }
    }

    /// Population variance of the temperatures, or 0.0 when empty.
    pub fn variance(&self) -> f64 {
        if self.temp.is_empty() {
            return 0.0;
        }
        let mean = self.mean_temperature();
        let sum_sq: f64 = self
            .temp
            .iter()
            .map(|temperature| {
                let deviation = temperature - mean;
                deviation * deviation
            })
            .sum();
        sum_sq / self.temp.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::{SIGMA_2D, Sph2d, SphError, cubic_spline_grad_factor, cubic_spline_kernel};
    use std::f64::consts::PI;

    fn lattice_positions(nx: usize, ny: usize, spacing: f64) -> Vec<[f64; 2]> {
        let mut positions = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                positions.push([ix as f64 * spacing, iy as f64 * spacing]);
            }
        }
        positions
    }

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / 9007199254740992.0
    }

    #[test]
    fn kernel_normalization_and_special_values() {
        let h = 1.7;
        // Simpson integration of 2 pi r W(r, h) over [0, 2h].
        let intervals = 20_000_usize;
        let dr = 2.0 * h / intervals as f64;
        let mut integral = 0.0;
        for k in 0..=intervals {
            let r = k as f64 * dr;
            let weight = if k == 0 || k == intervals {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            integral += weight * cubic_spline_kernel(r, h) * r;
        }
        integral *= 2.0 * PI * dr / 3.0;
        println!("kernel integral h={h}: {integral:.12}");
        assert!(
            (integral - 1.0).abs() < 1e-3,
            "2D integral {integral} not within 1e-3 of 1"
        );

        let w0_expected = SIGMA_2D / (h * h);
        assert!(
            (cubic_spline_kernel(0.0, h) - w0_expected).abs() < 1e-12 * w0_expected,
            "W(0) must equal sigma_2d / h^2"
        );
        assert!(
            (cubic_spline_kernel(h, h) - 0.25 * w0_expected).abs() < 1e-12 * w0_expected,
            "W(h): f(1) = 1/4"
        );
        assert!(
            (cubic_spline_kernel(0.5 * h, h) - (23.0 / 32.0) * w0_expected).abs()
                < 1e-12 * w0_expected,
            "W(h/2): f(1/2) = 23/32"
        );
        assert!(cubic_spline_kernel(2.0 * h, h).abs() < 1e-18, "W(2h) = 0");
        assert!(
            cubic_spline_kernel(2.5 * h, h).abs() < 1e-18,
            "W beyond support = 0"
        );

        let grad_h_expected = SIGMA_2D / (h * h * h) * 0.75;
        assert!(
            cubic_spline_grad_factor(0.0, h).abs() < 1e-18,
            "-dW/dr at 0 = 0"
        );
        assert!(
            (cubic_spline_grad_factor(h, h) - grad_h_expected).abs() < 1e-12 * grad_h_expected,
            "-dW/dr at r = h"
        );
        assert!(
            cubic_spline_grad_factor(2.0 * h, h).abs() < 1e-18,
            "-dW/dr at 2h = 0"
        );
        assert!(cubic_spline_grad_factor(0.3 * h, h) > 0.0);
        assert!(cubic_spline_grad_factor(1.9 * h, h) > 0.0);

        // h^2 W(r, h) depends on r/h only, so the kernel scales with h.
        let scaled_a = cubic_spline_kernel(0.3, 0.7) * 0.49;
        let scaled_b = cubic_spline_kernel(0.6, 1.4) * 1.96;
        assert!((scaled_a - scaled_b).abs() < 1e-15 * scaled_a);

        // Invalid inputs return zero rather than panicking.
        assert!(cubic_spline_kernel(-1.0, h).abs() < 1e-18);
        assert!(cubic_spline_kernel(0.5, 0.0).abs() < 1e-18);
        assert!(cubic_spline_grad_factor(-1.0, h).abs() < 1e-18);
        assert!(cubic_spline_grad_factor(0.5, -1.0).abs() < 1e-18);
    }

    #[test]
    fn density_summation_on_uniform_lattice() {
        let (nx, ny) = (15_usize, 15_usize);
        let h = 1.0;
        let mass = 1.7;
        let positions = lattice_positions(nx, ny, h);
        let temps = vec![1.0; nx * ny];
        let sph = Sph2d::new(positions, temps, mass, h, 0.0).unwrap();
        let rho = sph.density_summation();
        assert_eq!(rho.len(), nx * ny);

        // Interior particles are at least two lattice spacings from
        // every boundary, so their full kernel neighborhood (which
        // reaches only to offsets (+-1, +-1) with nonzero weight,
        // plus zero-weight (+-2, 0) and (0, +-2)) is present.
        let mut interior = Vec::new();
        for iy in 2..13 {
            for ix in 2..13 {
                interior.push(rho[iy * nx + ix]);
            }
        }
        let first = interior[0];
        for value in &interior {
            assert!(
                (value - first).abs() < 1e-12,
                "interior densities must agree by symmetry: {value} vs {first}"
            );
        }
        let expected = mass / (h * h);
        let ratio = first / expected;
        println!("interior density {first:.12} vs m/h^2 {expected:.12} ratio {ratio:.12}");
        assert!(
            (ratio - 1.0).abs() < 0.15,
            "lattice density ratio {ratio} not within 15 percent of 1"
        );

        // A lone particle sees only its self term.
        let lone = Sph2d::new(vec![[3.0, 4.0]], vec![1.0], mass, h, 0.0).unwrap();
        let lone_rho = lone.density_summation();
        let lone_expected = mass * SIGMA_2D / (h * h);
        assert!((lone_rho[0] - lone_expected).abs() < 1e-12 * lone_expected);
    }

    #[test]
    fn heat_is_conserved_over_many_steps() {
        let n = 60_usize;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut positions = Vec::with_capacity(n);
        for _ in 0..n {
            positions.push([4.0 * lcg_next(&mut state), 3.0 * lcg_next(&mut state)]);
        }
        let temps: Vec<f64> = (0..n).map(|i| if i < n / 2 { 2.5 } else { 0.5 }).collect();
        let mut sph = Sph2d::new(positions, temps, 1.3, 0.75, 0.8).unwrap();
        let heat_initial = sph.total_heat();
        let variance_initial = sph.variance();
        for _ in 0..200 {
            sph.step(0.01);
        }
        let heat_final = sph.total_heat();
        let drift_relative = (heat_final - heat_initial).abs() / heat_initial.abs();
        println!(
            "heat initial {heat_initial:.12} final {heat_final:.12} drift_relative {drift_relative:.3e}"
        );
        assert!(
            drift_relative < 1e-10,
            "relative heat drift {drift_relative} exceeds 1e-10"
        );
        assert!(
            sph.variance() < variance_initial,
            "diffusion must actually mix the temperatures"
        );
    }

    #[test]
    fn temperatures_relax_to_uniform_mean() {
        let (nx, ny) = (10_usize, 10_usize);
        let positions = lattice_positions(nx, ny, 1.0);
        let mut temps = Vec::with_capacity(nx * ny);
        for _iy in 0..ny {
            for ix in 0..nx {
                temps.push(if ix < nx / 2 { 2.0 } else { 0.0 });
            }
        }
        let mut sph = Sph2d::new(positions, temps, 1.0, 1.0, 1.0).unwrap();
        let variance_initial = sph.variance();
        assert!((variance_initial - 1.0).abs() < 1e-15);
        assert!((sph.mean_temperature() - 1.0).abs() < 1e-15);

        // Strict stopping at variance < 1e-8 (below the 1e-6 target)
        // makes the pointwise bound below comfortable: variance
        // 1e-6 alone bounds only the RMS deviation by 1e-3.
        let mut samples = vec![variance_initial];
        let mut steps_used = 0_usize;
        for step_index in 1..=20_000_usize {
            sph.step(0.05);
            let variance_now = sph.variance();
            if step_index % 250 == 0 {
                samples.push(variance_now);
            }
            if variance_now < 1e-8 {
                steps_used = step_index;
                break;
            }
        }
        let variance_final = sph.variance();
        if !steps_used.is_multiple_of(250) {
            samples.push(variance_final);
        }
        println!(
            "relaxation steps {steps_used} variance_initial {variance_initial:.6} variance_final {variance_final:.6e}"
        );
        assert!(
            steps_used > 0,
            "variance must fall below 1e-8 within the step budget"
        );
        assert!(
            variance_final < 1e-6 * variance_initial,
            "final variance {variance_final} not below 1e-6 of initial {variance_initial}"
        );
        for window in samples.windows(2) {
            assert!(
                window[1] < window[0],
                "variance samples must strictly decrease: {} then {}",
                window[0],
                window[1]
            );
        }
        assert!(
            (sph.mean_temperature() - 1.0).abs() < 1e-12,
            "mean temperature drifted from 1.0"
        );
        for temperature in sph.temperatures() {
            assert!(
                (temperature - 1.0).abs() < 1e-3,
                "temperature {temperature} not within 1e-3 of the mean 1.0"
            );
        }
    }

    #[test]
    fn single_pair_exchange_matches_formula() {
        let mut sph =
            Sph2d::new(vec![[0.0, 0.0], [1.0, 0.0]], vec![2.0, 0.0], 1.0, 1.0, 1.0).unwrap();
        let w = cubic_spline_grad_factor(1.0, 1.0);
        let exchange = 0.1 * 1.0 * 1.0 * w * (0.0 - 2.0);
        sph.step(0.1);
        assert!((sph.temp[0] - (2.0 + exchange)).abs() < 1e-15);
        assert!((sph.temp[1] - (0.0 - exchange)).abs() < 1e-15);
        assert!((sph.total_heat() - 2.0).abs() < 1e-15);
    }

    #[test]
    fn constructor_rejects_bad_inputs() {
        assert!(matches!(
            Sph2d::new(vec![[0.0, 0.0]], vec![], 1.0, 1.0, 1.0),
            Err(SphError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            Sph2d::new(vec![[0.0, 0.0]], vec![1.0], 0.0, 1.0, 1.0),
            Err(SphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            Sph2d::new(vec![[0.0, 0.0]], vec![1.0], 1.0, 0.0, 1.0),
            Err(SphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            Sph2d::new(vec![[0.0, 0.0]], vec![1.0], 1.0, 1.0, -1.0),
            Err(SphError::InvalidParameter { .. })
        ));
        assert!(matches!(
            Sph2d::new(vec![[0.0, 0.0]], vec![f64::NAN], 1.0, 1.0, 1.0),
            Err(SphError::InvalidParameter { .. })
        ));
        let message = SphError::DimensionMismatch {
            positions: 3,
            temperatures: 2,
        }
        .to_string();
        assert!(message.contains("3 positions vs 2 temperatures"));

        let mut empty = Sph2d::new(vec![], vec![], 1.0, 1.0, 1.0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(empty.variance().abs() < 1e-18);
        assert!(empty.total_heat().abs() < 1e-18);
        assert!(empty.density_summation().is_empty());
        empty.step(0.1);
    }
}
