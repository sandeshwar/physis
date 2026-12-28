//! A learned non-uniform advection–diffusion operator on a periodic 3D cube.
//!
//! The [`crate::advection3d::AdvectionOperator3D`] works because a uniform
//! velocity is a translation and its one-step finite-volume map is diagonal in
//! the periodic Fourier basis. A spatially varying velocity — the
//! [`TaylorGreen3D`] vortex, for example — is not a translation, so the map
//! couples Fourier modes and no diagonal multiplier can represent it.
//!
//! [`NonUniformOperator3D`] keeps a *banded* complex matrix over the retained
//! modes instead: every output mode `k` is a learned linear combination of the
//! input modes within `|k - k'|∞ <= 1` (and their conjugate partners, so a
//! real field maps to a real field). The band is the support of the velocity's
//! wavenumber-one coupling, which carries all but a few parts in 10⁵ of the
//! one-step map's energy. Training solves the least-squares problem for each
//! row directly with a small ridge term, against the finite-volume solver's own
//! step.

use physis_discir::{Grid3D, TaylorGreen3D};

use crate::data3d::Sample3D;
use crate::fft::Complex;
use crate::field3d::Field3D;
use crate::fourier3d::FourierBasis3D;
use crate::regime3d::{Regime3D, RegimeError3D};
use crate::runtime3d::Surrogate3D;
use crate::train::TrainingReport;

/// Largest mode difference retained in one row of the operator.
pub const COUPLING_RADIUS_3D: usize = 1;

/// Why training a [`NonUniformOperator3D`] failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonUniformTrainError {
    /// Training needs at least one sample.
    EmptySamples,
    /// The ridge parameter was not finite and strictly positive.
    InvalidRidge(f64),
    /// Cholesky factorisation hit a zero, negative, or non-finite pivot.
    NonPositivePivot {
        /// Canonical output row index being solved.
        row: usize,
        /// Diagonal pivot index inside the row's normal equations.
        index: usize,
        /// Pivot value encountered.
        pivot: f64,
    },
    /// The solved row weights contained a non-finite value.
    NonFiniteWeights {
        /// Canonical output row index being solved.
        row: usize,
    },
}

impl std::fmt::Display for NonUniformTrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NonUniformTrainError::EmptySamples => {
                write!(f, "training needs at least one sample")
            }
            NonUniformTrainError::InvalidRidge(ridge) => {
                write!(f, "ridge parameter {ridge} must be finite and positive")
            }
            NonUniformTrainError::NonPositivePivot { row, index, pivot } => {
                write!(
                    f,
                    "Cholesky factorisation failed for row {row} at pivot {index} ({pivot})"
                )
            }
            NonUniformTrainError::NonFiniteWeights { row } => {
                write!(f, "solved weights for row {row} contain a non-finite value")
            }
        }
    }
}

impl std::error::Error for NonUniformTrainError {}

/// Ridge-regularised least-squares settings for the non-uniform operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonUniformTrainConfig {
    /// Small positive diagonal added to the normal equations, so a row whose
    /// training inputs are rank-deficient still has a unique solution.
    pub ridge: f64,
}

impl Default for NonUniformTrainConfig {
    fn default() -> Self {
        Self { ridge: 1.0e-9 }
    }
}

/// One complex weight in a row of the learned operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledTerm {
    /// Canonical input mode (`FourierBasis3D::independent_mode` index).
    pub input: usize,
    /// Multiply the conjugate of the input coefficient (the `-k` partner).
    pub conjugate: bool,
    /// Learned complex weight.
    pub weight: Complex,
}

/// One row of the learned operator, indexed by its canonical output mode.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledRow {
    /// The canonical output mode this row produces.
    pub output: usize,
    /// The coupled input terms.
    pub terms: Vec<CoupledTerm>,
}

/// A banded learned advection–diffusion operator for one fixed non-uniform
/// velocity field.
#[derive(Clone, Debug)]
pub struct NonUniformOperator3D {
    basis: FourierBasis3D,
    regime: Regime3D,
    velocity: TaylorGreen3D,
    max_speed: f64,
    rows: Vec<CoupledRow>,
}

impl NonUniformOperator3D {
    /// An identity-initialised operator for `velocity`.
    ///
    /// # Errors
    ///
    /// Returns [`RegimeError3D::OutOfVelocity`] when the sampled velocity
    /// exceeds the regime's speed band.
    ///
    /// # Panics
    ///
    /// Panics when `regime` and `basis` disagree on the lattice.
    pub fn new(
        basis: FourierBasis3D,
        regime: Regime3D,
        velocity: TaylorGreen3D,
    ) -> Result<Self, RegimeError3D> {
        assert!(
            regime.matches(&basis),
            "regime and 3D Fourier basis disagree on the lattice"
        );
        let grid = Grid3D::new(
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            basis.nx(),
            basis.ny(),
            basis.nz(),
        )
        .expect("valid operator lattice");
        let max_speed = velocity.face_velocity(&grid).max_speed();
        regime.check_speed(max_speed)?;
        let rows = (0..basis.independent_count())
            .map(|output| {
                let terms = coupling_terms(&basis, output)
                    .into_iter()
                    .map(|(input, conjugate)| CoupledTerm {
                        input,
                        conjugate,
                        weight: if input == output && !conjugate {
                            Complex::new(1.0, 0.0)
                        } else {
                            Complex::ZERO
                        },
                    })
                    .collect();
                CoupledRow { output, terms }
            })
            .collect();
        Ok(Self {
            basis,
            regime,
            velocity,
            max_speed,
            rows,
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

    /// The Taylor–Green velocity field this operator was trained for.
    pub fn velocity(&self) -> TaylorGreen3D {
        self.velocity
    }

    /// The largest sampled speed of that velocity field, in m/s.
    pub fn max_speed(&self) -> f64 {
        self.max_speed
    }

    /// The learned rows, one per canonical output mode.
    pub fn rows(&self) -> &[CoupledRow] {
        &self.rows
    }

    /// Number of learned complex weights.
    pub fn parameter_count(&self) -> usize {
        self.rows.iter().map(|row| row.terms.len()).sum()
    }

    /// Applies the operator to a field without any conservation fix-up.
    pub fn apply(&self, field: &Field3D) -> Field3D {
        let coefs = self.basis.analysis(field);
        let canonical: Vec<Complex> = (0..self.basis.independent_count())
            .map(|index| {
                let (p, q, r) = self.basis.independent_mode(index);
                coefs[self.basis.slot(p, q, r)]
            })
            .collect();
        let mut out = vec![Complex::ZERO; self.basis.nx() * self.basis.ny() * self.basis.nz()];
        for row in &self.rows {
            let mut value = Complex::ZERO;
            for term in &row.terms {
                let input = canonical[term.input];
                let input = if term.conjugate { input.conj() } else { input };
                value = value + input * term.weight;
            }
            let (p, q, r) = self.basis.independent_mode(row.output);
            out[self.basis.slot(p, q, r)] = value;
            if p != 0 || q != 0 || r != 0 {
                out[self.basis.slot(-p, -q, -r)] = value.conj();
            }
        }
        self.basis.synthesis(&out)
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
}

/// The canonical input terms that couple to canonical output mode `output`.
///
/// A constant field is an exact fixed point of periodic advection–diffusion
/// with a divergence-free velocity: the domain mean is unchanged by every flux
/// divergence. The learned operator enforces that by construction — the DC
/// output is the DC input and the DC input does not leak into other modes —
/// so a constant state stays constant instead of picking up a spurious shape.
fn coupling_terms(basis: &FourierBasis3D, output: usize) -> Vec<(usize, bool)> {
    if output == 0 {
        return vec![(0, false)];
    }
    let (p, q, r) = basis.independent_mode(output);
    let radius = COUPLING_RADIUS_3D as isize;
    let band = basis.k_band() as isize;
    let mut terms: Vec<(usize, bool)> = Vec::new();
    for pp in (p - radius).max(-band)..=(p + radius).min(band) {
        for qq in (q - radius).max(-band)..=(q + radius).min(band) {
            for rr in (r - radius).max(-band)..=(r + radius).min(band) {
                if pp == 0 && qq == 0 && rr == 0 {
                    continue;
                }
                let (cp, cq, cr, conjugate) = if FourierBasis3D::is_canonical(pp, qq, rr) {
                    (pp, qq, rr, false)
                } else {
                    (-pp, -qq, -rr, true)
                };
                let input = basis
                    .independent_index(cp, cq, cr)
                    .expect("coupled mode is retained");
                if !terms.contains(&(input, conjugate)) {
                    terms.push((input, conjugate));
                }
            }
        }
    }
    terms
}

/// Canonical Fourier coefficients of a field.
fn canonical_spectrum(basis: &FourierBasis3D, field: &Field3D) -> Vec<Complex> {
    let coefs = basis.analysis(field);
    (0..basis.independent_count())
        .map(|index| {
            let (p, q, r) = basis.independent_mode(index);
            coefs[basis.slot(p, q, r)]
        })
        .collect()
}

/// Trains `operator` on `samples` by solving one ridge-regularised least-squares
/// problem per output mode.
///
/// # Panics
///
/// Panics if [`try_train_nonuniform_3d`] returns an error.
pub fn train_nonuniform_3d(
    operator: &mut NonUniformOperator3D,
    samples: &[Sample3D],
    config: &NonUniformTrainConfig,
) -> TrainingReport {
    try_train_nonuniform_3d(operator, samples, config).expect("non-uniform 3D training failed")
}

/// Fallible version of [`train_nonuniform_3d`] that rejects invalid ridge
/// values, empty sample sets, and singular or non-finite normal equations.
///
/// # Errors
///
/// Returns [`NonUniformTrainError`] without mutating the operator when
/// validation fails or a row's Cholesky factorisation hits a non-positive or
/// non-finite pivot.
pub fn try_train_nonuniform_3d(
    operator: &mut NonUniformOperator3D,
    samples: &[Sample3D],
    config: &NonUniformTrainConfig,
) -> Result<TrainingReport, NonUniformTrainError> {
    if samples.is_empty() {
        return Err(NonUniformTrainError::EmptySamples);
    }
    if !(config.ridge.is_finite() && config.ridge > 0.0) {
        return Err(NonUniformTrainError::InvalidRidge(config.ridge));
    }
    let initial_loss = operator.loss(samples);
    let inputs: Vec<Vec<Complex>> = samples
        .iter()
        .map(|sample| canonical_spectrum(&operator.basis, &sample.input))
        .collect();
    let targets: Vec<Vec<Complex>> = samples
        .iter()
        .map(|sample| canonical_spectrum(&operator.basis, &sample.output))
        .collect();
    let mut solved_rows = Vec::with_capacity(operator.rows.len().saturating_sub(1));
    for (row_offset, row) in operator.rows.iter().skip(1).enumerate() {
        let count = row.terms.len();
        let mut gram = vec![Complex::ZERO; count * count];
        let mut rhs = vec![Complex::ZERO; count];
        for sample in 0..samples.len() {
            let features: Vec<Complex> = row
                .terms
                .iter()
                .map(|term| {
                    let value = inputs[sample][term.input];
                    if term.conjugate { value.conj() } else { value }
                })
                .collect();
            let target = targets[sample][row.output];
            for j in 0..count {
                let conj = features[j].conj();
                rhs[j] = rhs[j] + conj * target;
                for l in 0..count {
                    gram[j * count + l] = gram[j * count + l] + conj * features[l];
                }
            }
        }
        for index in 0..count {
            gram[index * count + index].re += config.ridge;
        }
        let weights = solve_hermitian(row_offset + 1, &gram, &rhs, count)?;
        if weights
            .iter()
            .any(|weight| !weight.re.is_finite() || !weight.im.is_finite())
        {
            return Err(NonUniformTrainError::NonFiniteWeights {
                row: row_offset + 1,
            });
        }
        solved_rows.push(weights);
    }
    for (row, weights) in operator.rows.iter_mut().skip(1).zip(solved_rows) {
        for (term, weight) in row.terms.iter_mut().zip(weights) {
            term.weight = weight;
        }
    }
    let final_loss = operator.loss(samples);
    Ok(TrainingReport {
        iterations: 1,
        initial_loss,
        final_loss,
        loss_history: vec![initial_loss, final_loss],
        final_gradient_norm: 0.0,
    })
}

/// Solves the Hermitian positive-definite system `gram * x = rhs` by Cholesky.
fn solve_hermitian(
    row: usize,
    gram: &[Complex],
    rhs: &[Complex],
    n: usize,
) -> Result<Vec<Complex>, NonUniformTrainError> {
    let mut lower = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = gram[i * n + j];
            for k in 0..j {
                sum = sum - lower[i * n + k] * lower[j * n + k].conj();
            }
            if i == j {
                if !sum.re.is_finite() || sum.re <= 0.0 {
                    return Err(NonUniformTrainError::NonPositivePivot {
                        row,
                        index: i,
                        pivot: sum.re,
                    });
                }
                let diag = sum.re.sqrt();
                if !diag.is_finite() || diag == 0.0 {
                    return Err(NonUniformTrainError::NonPositivePivot {
                        row,
                        index: i,
                        pivot: sum.re,
                    });
                }
                lower[i * n + i] = Complex::new(diag, 0.0);
            } else {
                let denom = lower[j * n + j].re;
                if !denom.is_finite() || denom == 0.0 {
                    return Err(NonUniformTrainError::NonPositivePivot {
                        row,
                        index: j,
                        pivot: denom,
                    });
                }
                lower[i * n + j] = sum.scale(1.0 / denom);
            }
        }
    }
    let mut y = vec![Complex::ZERO; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum = sum - lower[i * n + k] * y[k];
        }
        let denom = lower[i * n + i].re;
        if !denom.is_finite() || denom == 0.0 {
            return Err(NonUniformTrainError::NonPositivePivot {
                row,
                index: i,
                pivot: denom,
            });
        }
        y[i] = sum.scale(1.0 / denom);
    }
    let mut solution = vec![Complex::ZERO; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum = sum - lower[k * n + i].conj() * solution[k];
        }
        let denom = lower[i * n + i].re;
        if !denom.is_finite() || denom == 0.0 {
            return Err(NonUniformTrainError::NonPositivePivot {
                row,
                index: i,
                pivot: denom,
            });
        }
        solution[i] = sum.scale(1.0 / denom);
    }
    Ok(solution)
}

impl Surrogate3D for NonUniformOperator3D {
    type Error = RegimeError3D;

    fn step(&self, state: &Field3D) -> Result<Field3D, Self::Error> {
        self.regime.check(state, &self.basis)?;
        self.regime.check_speed(self.max_speed)?;
        Ok(self.apply(state))
    }
}
