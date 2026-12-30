//! A learned uniform advection–diffusion operator on a periodic 3D cube.
//!
//! Uniform advection on a periodic lattice is a translation, so the FVM step
//! is circulant and every complex 3D Fourier mode is an eigenfunction. This is
//! the same construction as [`crate::advection`] lifted to a cube:
//! [`AdvectionOperator3D`] stores one complex multiplier per conjugate pair of
//! retained modes `|p|, |q|, |r| <= k_band`, clipped to modulus below one, and
//! applies it as analysis → diagonal multiply → synthesis.
//!
//! Training is the same diagonally preconditioned full-batch gradient descent
//! on the mean squared L2 loss with the analytic complex gradient.

use crate::advection::AdvectionTrainConfig;
use crate::data3d::Sample3D;
use crate::fft::Complex;
use crate::field3d::Field3D;
use crate::fourier3d::FourierBasis3D;
use crate::regime3d::{Regime3D, RegimeError3D};
use crate::runtime3d::Surrogate3D;
use crate::spectral::MULTIPLIER_LIMIT;
use crate::train::TrainingReport;

/// Diagonal complex 3D advection–diffusion operator with one learned multiplier
/// per conjugate pair of retained Fourier modes.
#[derive(Clone, Debug)]
pub struct AdvectionOperator3D {
    basis: FourierBasis3D,
    regime: Regime3D,
    velocity: [f64; 3],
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

/// Projects a multiplier onto the Hermitian, contractive representation: the
/// DC mode must have a real multiplier, and every mode must contract.
fn project(basis: &FourierBasis3D, index: usize, mut multiplier: Complex) -> Complex {
    let (p, q, r) = basis.independent_mode(index);
    if p == 0 && q == 0 && r == 0 {
        multiplier.im = 0.0;
    }
    contractive(multiplier)
}

impl AdvectionOperator3D {
    /// An operator with identity multipliers and the given uniform velocity.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D::OutOfVelocity`] when the velocity lies outside
    /// the regime's speed band.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn new(
        basis: FourierBasis3D,
        regime: Regime3D,
        velocity: [f64; 3],
    ) -> Result<Self, RegimeError3D> {
        Self::from_multipliers(basis, regime, velocity, &[])
    }

    /// An operator with given multipliers, or the identity for a short slice.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D::OutOfVelocity`] when the velocity lies outside
    /// the regime's speed band.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn from_multipliers(
        basis: FourierBasis3D,
        regime: Regime3D,
        velocity: [f64; 3],
        multipliers: &[Complex],
    ) -> Result<Self, RegimeError3D> {
        assert!(
            regime.matches(&basis),
            "regime and 3D Fourier basis disagree on the lattice"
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
    pub fn basis(&self) -> &FourierBasis3D {
        &self.basis
    }

    /// The accepted input regime.
    pub fn regime(&self) -> &Regime3D {
        &self.regime
    }

    /// The uniform velocity this operator was trained for.
    pub fn velocity(&self) -> [f64; 3] {
        self.velocity
    }

    /// The free complex multipliers, one per conjugate pair.
    pub fn params(&self) -> &[Complex] {
        &self.params
    }

    /// Replaces the free multipliers, projecting them into the contractive
    /// Hermitian disk.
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

    /// Multiplier of signed mode `(p, q, r)`, or `None` outside the band.
    pub fn multiplier(&self, p: isize, q: isize, r: isize) -> Option<Complex> {
        let index = self.basis.independent_index(p, q, r)?;
        let multiplier = project(&self.basis, index, self.params[index]);
        if FourierBasis3D::is_canonical(p, q, r) {
            Some(multiplier)
        } else {
            Some(multiplier.conj())
        }
    }

    /// Applies the operator to a field without any conservation fix-up.
    pub fn apply(&self, field: &Field3D) -> Field3D {
        self.apply_coefficients(self.basis.analysis(field))
    }

    fn apply_coefficients(&self, mut coefs: Vec<Complex>) -> Field3D {
        let mut table = vec![Complex::ZERO; self.basis.mode_count()];
        for index in 0..self.basis.independent_count() {
            let (p, q, r) = self.basis.independent_mode(index);
            let multiplier = project(&self.basis, index, self.params[index]);
            table[self.basis.mode_index(p, q, r).expect("retained")] = multiplier;
            if p != 0 || q != 0 || r != 0 {
                table[self.basis.mode_index(-p, -q, -r).expect("retained")] = multiplier.conj();
            }
        }
        for k in 0..self.basis.nz() {
            let rs = FourierBasis3D::signed(k, self.basis.nz());
            for j in 0..self.basis.ny() {
                let qs = FourierBasis3D::signed(j, self.basis.ny());
                for i in 0..self.basis.nx() {
                    let ps = FourierBasis3D::signed(i, self.basis.nx());
                    let slot = i + self.basis.nx() * (j + self.basis.ny() * k);
                    coefs[slot] = match self.basis.mode_index(ps, qs, rs) {
                        Some(index) => coefs[slot] * table[index],
                        None => Complex::ZERO,
                    };
                }
            }
        }
        self.basis.synthesis(&coefs)
    }

    /// Mean squared error of the operator over `samples`, in field space.
    pub fn loss(&self, samples: &[Sample3D]) -> f64 {
        let elements = samples.len().max(1) as f64
            * self.basis.nx() as f64
            * self.basis.ny() as f64
            * self.basis.nz() as f64;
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

    /// Caches the spectra of a 3D training set.
    pub fn prepare(&self, samples: &[Sample3D]) -> AdvectionPairs3D {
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
                let (p, q, r) = self.basis.independent_mode(index);
                self.basis.slot(p, q, r)
            })
            .collect();
        let weights: Vec<f64> = (0..self.basis.independent_count())
            .map(|index| {
                let (p, q, r) = self.basis.independent_mode(index);
                if p == 0 && q == 0 && r == 0 { 1.0 } else { 2.0 }
            })
            .collect();
        let outside: Vec<f64> = targets
            .iter()
            .map(|target| {
                let mut energy = 0.0;
                for k in 0..self.basis.nz() {
                    let rs = FourierBasis3D::signed(k, self.basis.nz());
                    for j in 0..self.basis.ny() {
                        let qs = FourierBasis3D::signed(j, self.basis.ny());
                        for i in 0..self.basis.nx() {
                            let ps = FourierBasis3D::signed(i, self.basis.nx());
                            if self.basis.mode_index(ps, qs, rs).is_none() {
                                energy += target[i + self.basis.nx() * (j + self.basis.ny() * k)]
                                    .norm_sqr();
                            }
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
        AdvectionPairs3D {
            inputs,
            targets,
            slots,
            weights,
            outside,
            energy,
        }
    }

    /// Loss and complex gradient on cached 3D spectra.
    ///
    /// The retained band is summed over conjugate pairs: a pair contributes
    /// `2 |m X - T|²` and the DC mode `1 |m X - T|²`, the field Parseval sum.
    /// The gradient with respect to `(Re m, Im m)` is therefore
    /// `weight * 2 conj(X) R / (M N)`.
    pub fn measure(&self, pairs: &AdvectionPairs3D) -> (f64, Vec<Complex>) {
        let count = pairs.inputs.len().max(1);
        let elements = (self.basis.nx() * self.basis.ny() * self.basis.nz()) as f64;
        let scale = 2.0 / count as f64 / elements;
        let multipliers: Vec<Complex> = self
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| project(&self.basis, index, *param))
            .collect();
        let mut grad = vec![Complex::ZERO; self.params.len()];
        let mut loss: f64 = pairs.outside.iter().sum();
        for (input, target) in pairs.inputs.iter().zip(&pairs.targets) {
            for (index, &slot) in pairs.slots.iter().enumerate() {
                let weight = pairs.weights[index];
                let x = input[slot];
                let residual = multipliers[index] * x - target[slot];
                loss += weight * residual.norm_sqr();
                grad[index] = grad[index] + (x.conj() * residual).scale(scale * weight);
            }
        }
        (loss / (count as f64 * elements), grad)
    }
}

/// Cached spectra of a 3D training set.
#[derive(Clone, Debug)]
pub struct AdvectionPairs3D {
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

/// Trains `operator` on 3D `samples` with diagonally preconditioned gradient
/// descent.
pub fn train_advection_3d(
    operator: &mut AdvectionOperator3D,
    samples: &[Sample3D],
    config: &AdvectionTrainConfig,
) -> TrainingReport {
    assert!(!samples.is_empty(), "training needs at least one sample");
    let pairs = operator.prepare(samples);
    let count = samples.len() as f64;
    let elements = (operator.basis().nx() * operator.basis().ny() * operator.basis().nz()) as f64;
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

impl Surrogate3D for AdvectionOperator3D {
    type Error = RegimeError3D;

    fn step(&self, state: &Field3D) -> Result<Field3D, Self::Error> {
        self.regime.check_field(state)?;
        let coefs = self.basis.analysis(state);
        self.regime.check_tail(self.basis.tail_fraction(&coefs))?;
        self.regime.check_velocity(self.velocity)?;
        Ok(self.apply_coefficients(coefs))
    }
}
