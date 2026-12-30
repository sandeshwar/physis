//! A learned uniform advection–diffusion operator on a periodic lattice.
//!
//! A uniform velocity is a translation. On a periodic lattice the translation
//! is circulant, so every complex Fourier mode is an eigenfunction with
//! multiplier `exp(-i k · u dt)`, and the diffusion multiplier
//! `exp(-alpha |k|² dt)` multiplies it in the same basis. [`AdvectionOperator`]
//! keeps one complex multiplier per conjugate pair of retained modes
//! `|p|, |q| <= k_band`, clipped to a modulus below one so the learned map can
//! rotate (advect) and contract (diffuse) a mode but never amplify it.
//!
//! Training is full-batch gradient descent on the mean squared L2 loss with
//! the analytic complex gradient. Each parameter takes its own diagonal
//! learning rate, `lr * gradient / curvature`, where the curvature is the mean
//! input energy of that mode; that is the natural metric for a diagonal linear
//! model and converges in a few iterations at every wavenumber. The gradient
//! is verified against central differences in `tests/advection.rs`.

use crate::data::Sample;
use crate::fft::Complex;
use crate::field::Field;
use crate::fourier::FourierBasis;
use crate::regime::{Regime, RegimeError};
use crate::runtime::Surrogate;
use crate::spectral::MULTIPLIER_LIMIT;
use crate::train::TrainingReport;

/// Diagonal gradient-descent settings for the advection operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdvectionTrainConfig {
    /// Number of full-batch steps.
    pub iterations: usize,
    /// Dimensionless step along the natural metric (`1` is the exact
    /// least-squares step for a diagonal model, `0.5` is a safe half step).
    pub learning_rate: f64,
}

impl Default for AdvectionTrainConfig {
    fn default() -> Self {
        Self {
            iterations: 20,
            learning_rate: 0.5,
        }
    }
}

/// Diagonal complex advection–diffusion operator with one learned multiplier
/// per conjugate pair of retained Fourier modes.
#[derive(Clone, Debug)]
pub struct AdvectionOperator {
    basis: FourierBasis,
    regime: Regime,
    velocity: [f64; 2],
    params: Vec<Complex>,
}

/// Clips a complex multiplier to modulus `MULTIPLIER_LIMIT`.
fn contractive(multiplier: Complex) -> Complex {
    if !multiplier.re.is_finite() || !multiplier.im.is_finite() {
        return Complex::ZERO;
    }
    let magnitude = multiplier.re.hypot(multiplier.im);
    if !magnitude.is_finite() {
        return Complex::ZERO;
    }
    if magnitude > MULTIPLIER_LIMIT {
        multiplier.scale(MULTIPLIER_LIMIT / magnitude)
    } else {
        multiplier
    }
}

/// Projects a multiplier onto the real, contractive representation: a
/// self-conjugate mode (the DC) must have a real multiplier, because the
/// imaginary part would be discarded by the real-part synthesis anyway.
fn project(basis: &FourierBasis, index: usize, mut multiplier: Complex) -> Complex {
    let (p, q) = basis.independent_mode(index);
    if p == 0 && q == 0 {
        multiplier.im = 0.0;
    }
    contractive(multiplier)
}

impl AdvectionOperator {
    /// An operator with identity multipliers and the given uniform velocity.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError::OutOfVelocity`] when the velocity lies outside
    /// the regime's speed band.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn new(
        basis: FourierBasis,
        regime: Regime,
        velocity: [f64; 2],
    ) -> Result<Self, RegimeError> {
        Self::from_multipliers(basis, regime, velocity, &[])
    }

    /// An operator with given multipliers, or the identity for a short slice.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError::OutOfVelocity`] when the velocity lies outside
    /// the regime's speed band.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn from_multipliers(
        basis: FourierBasis,
        regime: Regime,
        velocity: [f64; 2],
        multipliers: &[Complex],
    ) -> Result<Self, RegimeError> {
        assert!(
            regime.matches(&basis),
            "regime and Fourier basis disagree on the lattice"
        );
        regime.check_velocity(velocity)?;
        let mut params = vec![Complex::new(1.0, 0.0); basis.independent_count()];
        for (index, param) in params.iter_mut().enumerate() {
            *param = match multipliers.get(index) {
                Some(&value) => project(&basis, index, value),
                None => project(&basis, index, *param),
            };
        }
        Ok(Self {
            basis,
            regime,
            velocity,
            params,
        })
    }

    /// The Fourier basis.
    pub fn basis(&self) -> &FourierBasis {
        &self.basis
    }

    /// The accepted input regime.
    pub fn regime(&self) -> &Regime {
        &self.regime
    }

    /// The uniform velocity this operator was trained for.
    pub fn velocity(&self) -> [f64; 2] {
        self.velocity
    }

    /// The free complex multipliers, one per conjugate pair.
    pub fn params(&self) -> &[Complex] {
        &self.params
    }

    /// Replaces the free multipliers, projecting them into the contractive
    /// disk.
    pub fn set_params(&mut self, params: Vec<Complex>) {
        assert_eq!(
            params.len(),
            self.basis.independent_count(),
            "wrong parameter count"
        );
        self.params = params
            .into_iter()
            .enumerate()
            .map(|(index, value)| project(&self.basis, index, value))
            .collect();
    }

    /// Multiplier of signed mode `(p, q)`, or `None` outside the band.
    pub fn multiplier(&self, p: isize, q: isize) -> Option<Complex> {
        let index = self.basis.independent_index(p, q)?;
        let multiplier = project(&self.basis, index, self.params[index]);
        if FourierBasis::is_canonical(p, q) {
            Some(multiplier)
        } else {
            Some(multiplier.conj())
        }
    }

    /// Applies the operator to a field without any conservation fix-up.
    pub fn apply(&self, field: &Field) -> Field {
        self.apply_coefficients(self.basis.analysis(field))
    }

    fn apply_coefficients(&self, mut coefs: Vec<Complex>) -> Field {
        for q in 0..self.basis.ny() {
            let qs = FourierBasis::signed(q, self.basis.ny());
            for p in 0..self.basis.nx() {
                let ps = FourierBasis::signed(p, self.basis.nx());
                let slot = p + q * self.basis.nx();
                coefs[slot] = match self.multiplier(ps, qs) {
                    Some(multiplier) => coefs[slot] * multiplier,
                    None => Complex::ZERO,
                };
            }
        }
        self.basis.synthesis(&coefs)
    }

    /// Mean squared error of the operator over `samples`, in field space.
    pub fn loss(&self, samples: &[Sample]) -> f64 {
        let elements =
            samples.len().max(1) as f64 * self.basis.nx() as f64 * self.basis.ny() as f64;
        let total: f64 = samples
            .iter()
            .map(|sample| {
                let predicted = self.apply(&sample.input);
                predicted
                    .values()
                    .iter()
                    .zip(sample.output.values())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
            })
            .sum();
        total / elements
    }

    /// Caches the spectra of a training set.
    pub fn prepare(&self, samples: &[Sample]) -> AdvectionPairs {
        let inputs: Vec<Vec<Complex>> = samples
            .iter()
            .map(|sample| self.basis.analysis(&sample.input))
            .collect();
        let targets: Vec<Vec<Complex>> = samples
            .iter()
            .map(|sample| self.basis.analysis(&sample.output))
            .collect();
        let slots: Vec<usize> = (0..self.basis.independent_count())
            .map(|index| {
                let (p, q) = self.basis.independent_mode(index);
                self.basis.slot(p, q)
            })
            .collect();
        let weights: Vec<f64> = (0..self.basis.independent_count())
            .map(|index| {
                let (p, q) = self.basis.independent_mode(index);
                if p == 0 && q == 0 { 1.0 } else { 2.0 }
            })
            .collect();
        let outside: Vec<f64> = targets
            .iter()
            .map(|target| {
                let mut energy = 0.0;
                for q in 0..self.basis.ny() {
                    let qs = FourierBasis::signed(q, self.basis.ny());
                    for p in 0..self.basis.nx() {
                        let ps = FourierBasis::signed(p, self.basis.nx());
                        if self.basis.mode_index(ps, qs).is_none() {
                            energy += target[p + q * self.basis.nx()].norm_sqr();
                        }
                    }
                }
                energy
            })
            .collect();
        let energy: Vec<f64> = slots
            .iter()
            .zip(&weights)
            .map(|(&slot, &weight)| {
                weight
                    * inputs
                        .iter()
                        .map(|input| input[slot].norm_sqr())
                        .sum::<f64>()
            })
            .collect();
        AdvectionPairs {
            inputs,
            targets,
            slots,
            weights,
            outside,
            energy,
        }
    }

    /// Loss and complex gradient on cached spectra.
    ///
    /// The retained band is summed over conjugate pairs: a pair contributes
    /// `2 |m X - T|²` and the DC mode `1 |m X - T|²`, which is exactly the
    /// field-space Parseval sum. The gradient with respect to `(Re m, Im m)` is
    /// therefore `weight * 2 conj(X) R / (M N)`.
    pub fn measure(&self, pairs: &AdvectionPairs) -> (f64, Vec<Complex>) {
        let count = pairs.inputs.len().max(1);
        let elements = (self.basis.nx() * self.basis.ny()) as f64;
        let scale = 2.0 / count as f64 / elements;
        let mut grad = vec![Complex::ZERO; self.params.len()];
        let mut loss: f64 = pairs.outside.iter().sum();
        for (input, target) in pairs.inputs.iter().zip(&pairs.targets) {
            for (index, &slot) in pairs.slots.iter().enumerate() {
                let weight = pairs.weights[index];
                let x = input[slot];
                let residual = project(&self.basis, index, self.params[index]) * x - target[slot];
                loss += weight * residual.norm_sqr();
                grad[index] = grad[index] + (x.conj() * residual).scale(scale * weight);
            }
        }
        (loss / (count as f64 * elements), grad)
    }
}

/// Cached spectra of a training set for the advection operator.
#[derive(Clone, Debug)]
pub struct AdvectionPairs {
    /// Orthonormal input spectra.
    pub inputs: Vec<Vec<Complex>>,
    /// Orthonormal target spectra.
    pub targets: Vec<Vec<Complex>>,
    /// Coefficient slot of the canonical mode of each conjugate pair.
    slots: Vec<usize>,
    /// `1` for the DC mode, `2` for a conjugate pair.
    weights: Vec<f64>,
    /// Target energy above the retained band, per sample.
    outside: Vec<f64>,
    /// Weighted sum over samples of the squared input coefficient, per mode.
    energy: Vec<f64>,
}

/// Trains `operator` on `samples` with diagonally preconditioned gradient
/// descent.
pub fn train_advection(
    operator: &mut AdvectionOperator,
    samples: &[Sample],
    config: &AdvectionTrainConfig,
) -> TrainingReport {
    assert!(!samples.is_empty(), "training needs at least one sample");
    let pairs = operator.prepare(samples);
    let count = samples.len() as f64;
    let elements = (operator.basis().nx() * operator.basis().ny()) as f64;
    let curvature: Vec<f64> = pairs
        .energy
        .iter()
        .map(|energy| 2.0 * energy / (count * elements))
        .collect();
    let (initial_loss, mut gradient) = operator.measure(&pairs);
    let mut loss_history = Vec::with_capacity(config.iterations + 1);
    loss_history.push(initial_loss);
    let mut loss = initial_loss;
    for _ in 0..config.iterations {
        let params: Vec<Complex> = operator
            .params()
            .iter()
            .zip(&gradient)
            .zip(&curvature)
            .map(|((param, grad), curvature)| {
                let curvature = curvature.max(1.0e-30);
                let step = grad.scale(config.learning_rate / curvature);
                *param - step
            })
            .collect();
        operator.set_params(params);
        let (next_loss, next_gradient) = operator.measure(&pairs);
        loss = next_loss;
        gradient = next_gradient;
        loss_history.push(loss);
    }
    TrainingReport {
        iterations: config.iterations,
        initial_loss,
        final_loss: loss,
        loss_history,
        final_gradient_norm: gradient.iter().map(|g| g.norm_sqr()).sum::<f64>().sqrt(),
    }
}

impl Surrogate for AdvectionOperator {
    type Error = RegimeError;

    fn step(&self, state: &Field) -> Result<Field, Self::Error> {
        self.regime.check_field(state)?;
        let coefs = self.basis.analysis(state);
        self.regime.check_tail(self.basis.tail_fraction(&coefs))?;
        self.regime.check_velocity(self.velocity)?;
        Ok(self.apply_coefficients(coefs))
    }
}
