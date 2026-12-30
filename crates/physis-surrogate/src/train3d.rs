//! The reproducible 3D training setup: a 16³ periodic cube, four modes per
//! axis, 64 training pairs and 32 held-out pairs from a fixed seed.

use crate::advection::AdvectionTrainConfig;
use crate::advection3d::{AdvectionOperator3D, train_advection_3d};
use crate::data3d::{Dataset3D, Solver3D};
use crate::fourier3d::FourierBasis3D;
use crate::nonuniform3d::{NonUniformOperator3D, NonUniformTrainConfig, train_nonuniform_3d};
use crate::regime3d::{Regime3D, RegimeError3D};
use crate::train::TrainingReport;
use physis_discir::{Grid3D, TaylorGreen3D};

/// Lattice cells per axis of the shipped 3D setup.
pub const LATTICE_3D: usize = 16;
/// Highest signed wavenumber retained by the 3D operator.
pub const K_BAND_3D: usize = 4;
/// Highest signed wavenumber present in the 3D training fields.
pub const K_DATA_3D: usize = 4;
/// Diffusivity of the 3D training regime, in m²/s.
pub const ALPHA_3D: f64 = 1.0e-3;
/// 3D training pairs.
pub const TRAIN_SAMPLES_3D: usize = 64;
/// 3D held-out pairs.
pub const HELD_OUT_SAMPLES_3D: usize = 32;
/// Seed of the whole 3D setup (the same seed the 2D setup uses).
pub const SEED_3D: u64 = 20_261_223;
/// Largest speed, in m/s, the 3D advection regime accepts.
///
/// With `dt = 0.05 dx² / alpha` and `dx = 1/16` at `alpha = 1e-3`, the
/// axis Courant number is `u dt / dx = u * 3.125`; `0.06` gives `cfl = 0.1875`
/// per axis and `0.325` diagonally, inside the Heun advection–diffusion limit.
pub const MAX_SPEED_3D: f64 = 0.06;
/// Peak speed of the shipped Taylor–Green vortex, in m/s.
pub const TAYLOR_GREEN_AMPLITUDE_3D: f64 = 0.05;
/// Largest Taylor–Green amplitude inside the trained speed band, in m/s.
pub const MAX_TAYLOR_GREEN_AMPLITUDE_3D: f64 = 0.06;
/// Highest wavenumber present in the Taylor–Green training fields.
///
/// One mode below the retained band, so the velocity's wavenumber-one coupling
/// keeps the advected field almost entirely inside the band.
pub const TAYLOR_GREEN_K_DATA_3D: usize = 3;
/// Taylor–Green training pairs.
pub const TAYLOR_GREEN_TRAIN_SAMPLES_3D: usize = 128;
/// Taylor–Green held-out pairs.
pub const TAYLOR_GREEN_HELD_OUT_SAMPLES_3D: usize = 32;

/// Everything the 3D acceptance tests need, built the one documented way.
#[derive(Clone, Debug)]
pub struct Setup3D {
    /// The reference solver (also the data source).
    pub solver: Solver3D,
    /// The accepted input regime, including the speed band.
    pub regime: Regime3D,
    /// The trained operator.
    pub operator: AdvectionOperator3D,
    /// Training and held-out pairs.
    pub dataset: Dataset3D,
    /// Training history.
    pub training: TrainingReport,
}

/// Builds and trains the 3D operator for one velocity on an `n³` cube.
///
/// # Errors
///
/// Returns [`RegimeError3D`] if the lattice or training set is invalid, the
/// velocity lies outside the speed band or a field leaves the state regime.
pub fn advection_setup_3d(
    n: usize,
    velocity: [f64; 3],
    config: &AdvectionTrainConfig,
    train_samples: usize,
    held_out_samples: usize,
) -> Result<Setup3D, RegimeError3D> {
    if train_samples == 0 {
        return Err(RegimeError3D::EmptyTrainingSet);
    }
    let basis = FourierBasis3D::new(n, n, n, K_BAND_3D).map_err(RegimeError3D::InvalidBasis)?;
    let regime = Regime3D::periodic(n, n, n, K_BAND_3D, MAX_SPEED_3D);
    regime.check_velocity(velocity)?;
    let solver = Solver3D::advection_diffusion(n, 1.0, velocity, ALPHA_3D);
    let dataset = Dataset3D::generate(
        &solver,
        &regime,
        K_DATA_3D,
        train_samples,
        held_out_samples,
        SEED_3D,
    )?;
    let mut operator = AdvectionOperator3D::new(basis, regime, velocity)?;
    let training = train_advection_3d(&mut operator, &dataset.train, config);
    Ok(Setup3D {
        solver,
        regime,
        operator,
        dataset,
        training,
    })
}

/// Builds and trains the shipped 3D operator for one velocity.
///
/// # Errors
///
/// Returns [`RegimeError3D`] if the velocity lies outside the speed band or a
/// generated field leaves the state regime.
pub fn standard3d_setup(
    velocity: [f64; 3],
    config: &AdvectionTrainConfig,
) -> Result<Setup3D, RegimeError3D> {
    advection_setup_3d(
        LATTICE_3D,
        velocity,
        config,
        TRAIN_SAMPLES_3D,
        HELD_OUT_SAMPLES_3D,
    )
}

/// Everything the Taylor–Green acceptance tests need, built the one documented
/// way.
#[derive(Clone, Debug)]
pub struct TaylorGreenSetup3D {
    /// The reference solver carrying the Taylor–Green face velocity.
    pub solver: Solver3D,
    /// The accepted input regime, including the speed band.
    pub regime: Regime3D,
    /// The trained non-uniform operator.
    pub operator: NonUniformOperator3D,
    /// Training and held-out pairs.
    pub dataset: Dataset3D,
    /// Training history.
    pub training: TrainingReport,
    /// The Taylor–Green velocity field itself.
    pub velocity: TaylorGreen3D,
}

/// Builds and trains the non-uniform operator for a Taylor–Green vortex of
/// amplitude `amplitude` (m/s) on the trained 16³ cube.
///
/// # Errors
///
/// Returns [`RegimeError3D`] if the sampled velocity lies outside the speed
/// band or a generated field leaves the state regime.
pub fn taylor_green_setup_3d(
    amplitude: f64,
    config: &NonUniformTrainConfig,
    train_samples: usize,
    held_out_samples: usize,
) -> Result<TaylorGreenSetup3D, RegimeError3D> {
    let grid = Grid3D::cube(1.0, LATTICE_3D).expect("valid Taylor–Green lattice");
    let velocity = TaylorGreen3D::new(amplitude);
    let face_velocity = velocity.face_velocity(&grid);
    let solver = Solver3D::from_velocity_field(grid, face_velocity, ALPHA_3D);
    let regime = Regime3D::periodic(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D, MAX_SPEED_3D);
    regime.check_speed(solver.max_speed())?;
    let dataset = Dataset3D::generate(
        &solver,
        &regime,
        TAYLOR_GREEN_K_DATA_3D,
        train_samples,
        held_out_samples,
        SEED_3D,
    )?;
    let basis =
        FourierBasis3D::new(LATTICE_3D, LATTICE_3D, LATTICE_3D, K_BAND_3D).expect("valid lattice");
    let mut operator = NonUniformOperator3D::new(basis, regime, velocity)?;
    let training = train_nonuniform_3d(&mut operator, &dataset.train, config);
    Ok(TaylorGreenSetup3D {
        solver,
        regime,
        operator,
        dataset,
        training,
        velocity,
    })
}

/// Builds and trains the shipped Taylor–Green operator.
///
/// # Errors
///
/// Returns [`RegimeError3D`] if the sampled velocity lies outside the speed
/// band or a generated field leaves the state regime.
pub fn standard_taylor_green_setup(
    config: &NonUniformTrainConfig,
) -> Result<TaylorGreenSetup3D, RegimeError3D> {
    taylor_green_setup_3d(
        TAYLOR_GREEN_AMPLITUDE_3D,
        config,
        TAYLOR_GREEN_TRAIN_SAMPLES_3D,
        TAYLOR_GREEN_HELD_OUT_SAMPLES_3D,
    )
}
