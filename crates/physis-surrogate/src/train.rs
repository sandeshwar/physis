//! Plain gradient descent on the L2 loss, and the standard training setup.
//!
//! The gradient is analytic (see [`crate::spectral`]) and this loop is
//! full-batch, fixed-step, no momentum, no line search, no framework.
//! [`standard_setup`] is the reproducible configuration the acceptance numbers
//! in `docs/adr/0014-learned-surrogates.md` were measured with: a 32x32 lattice,
//! seven modes per axis, 64 training pairs and 32 held-out pairs from a fixed
//! seed.

use crate::advection::{AdvectionOperator, AdvectionTrainConfig, train_advection};
use crate::data::{Dataset, Sample, Solver};
use crate::fourier::FourierBasis;
use crate::regime::{Regime, RegimeError};
use crate::spectral::{SpectralBasis, SpectralOperator};

/// Lattice cells per axis of the shipped setup.
pub const LATTICE: usize = 32;
/// Highest cosine index retained by the operator.
pub const K_BAND: usize = 6;
/// Highest cosine index present in the training fields.
pub const K_DATA: usize = 6;
/// Diffusivity of the training regime, in m^2/s.
pub const ALPHA: f64 = 1.0e-3;
/// Training pairs.
pub const TRAIN_SAMPLES: usize = 64;
/// Held-out pairs.
pub const HELD_OUT_SAMPLES: usize = 32;
/// Seed of the whole setup.
pub const SEED: u64 = 20_261_223;
/// Largest speed, in m/s, the advection regime accepts.
///
/// With `dt = 0.05 dx^2 / alpha` and `dx = 1/32` this is `cfl = 0.234` along
/// an axis and `cfl = 0.166` per axis on a diagonal; the Heun step for the
/// second-order upwind advection is stable whenever `cfl + diff <= 0.5`.
pub const MAX_SPEED: f64 = 0.12;

/// Gradient-descent settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    /// Number of full-batch steps.
    pub iterations: usize,
    /// Fixed step length.
    pub learning_rate: f64,
}

impl Default for TrainConfig {
    /// The measured setup: 15 000 full-batch steps at `lr = 20`.
    ///
    /// The largest gradient-descent step that stays stable here is set by the
    /// strongest mode's curvature, about `lr = 22`; 20 keeps a small margin and
    /// still brings the held-out error down by two orders of magnitude from the
    /// identity map.
    fn default() -> Self {
        Self {
            iterations: 15_000,
            learning_rate: 20.0,
        }
    }
}

/// What training did.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingReport {
    /// Full-batch steps taken.
    pub iterations: usize,
    /// Loss before the first step.
    pub initial_loss: f64,
    /// Loss after the last step.
    pub final_loss: f64,
    /// Loss every step, starting with `initial_loss`.
    pub loss_history: Vec<f64>,
    /// Norm of the last gradient.
    pub final_gradient_norm: f64,
}

/// Trains `operator` on `samples` with plain gradient descent.
pub fn train(
    operator: &mut SpectralOperator,
    samples: &[Sample],
    config: &TrainConfig,
) -> TrainingReport {
    assert!(!samples.is_empty(), "training needs at least one sample");
    let pairs = operator.prepare(samples);
    let (initial_loss, mut gradient) = operator.measure(&pairs);
    let mut loss_history = Vec::with_capacity(config.iterations + 1);
    loss_history.push(initial_loss);
    let mut loss = initial_loss;
    for _ in 0..config.iterations {
        let params: Vec<f64> = operator
            .params()
            .iter()
            .zip(&gradient)
            .map(|(param, grad)| param - config.learning_rate * grad)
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
        final_gradient_norm: gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
    }
}

/// Everything the acceptance tests need, built the one documented way.
#[derive(Clone, Debug)]
pub struct Setup {
    /// The reference solver (also the data source).
    pub solver: Solver,
    /// The accepted input regime.
    pub regime: Regime,
    /// The trained operator.
    pub operator: SpectralOperator,
    /// Training and held-out pairs.
    pub dataset: Dataset,
    /// Training history.
    pub training: TrainingReport,
}

/// Builds and trains the shipped operator.
///
/// # Errors
///
/// Returns [`RegimeError`] if a generated field leaves the accepted regime.
pub fn standard_setup(config: &TrainConfig) -> Result<Setup, RegimeError> {
    let solver = Solver::diffusion(LATTICE, LATTICE, 1.0, ALPHA);
    let regime = Regime::standard(LATTICE, LATTICE, K_BAND);
    let dataset = Dataset::generate(
        &solver,
        &regime,
        K_DATA,
        TRAIN_SAMPLES,
        HELD_OUT_SAMPLES,
        SEED,
    )?;
    let basis = SpectralBasis::new(LATTICE, LATTICE, K_BAND).expect("valid lattice");
    let mut operator = SpectralOperator::new(basis, regime);
    let training = train(&mut operator, &dataset.train, config);
    Ok(Setup {
        solver,
        regime,
        operator,
        dataset,
        training,
    })
}

/// Everything the advection–diffusion acceptance tests need.
#[derive(Clone, Debug)]
pub struct AdvectionSetup {
    /// The reference solver (also the data source).
    pub solver: Solver,
    /// The accepted input regime, including the speed band.
    pub regime: Regime,
    /// The trained operator.
    pub operator: AdvectionOperator,
    /// Training and held-out pairs.
    pub dataset: Dataset,
    /// Training history.
    pub training: TrainingReport,
}

/// Builds and trains the advection–diffusion operator for one velocity.
///
/// # Errors
///
/// Returns [`RegimeError`] if the velocity lies outside the speed band or a
/// generated field leaves the state regime.
pub fn advection_setup(
    velocity: [f64; 2],
    config: &AdvectionTrainConfig,
) -> Result<AdvectionSetup, RegimeError> {
    let regime = Regime::advection(LATTICE, LATTICE, K_BAND, MAX_SPEED);
    regime.check_velocity(velocity)?;
    let solver = Solver::advection_diffusion(LATTICE, LATTICE, 1.0, velocity, ALPHA);
    let dataset = Dataset::generate(
        &solver,
        &regime,
        K_DATA,
        TRAIN_SAMPLES,
        HELD_OUT_SAMPLES,
        SEED,
    )?;
    let basis = FourierBasis::new(LATTICE, LATTICE, K_BAND).expect("valid lattice");
    let mut operator = AdvectionOperator::new(basis, regime, velocity)?;
    let training = train_advection(&mut operator, &dataset.train, config);
    Ok(AdvectionSetup {
        solver,
        regime,
        operator,
        dataset,
        training,
    })
}
