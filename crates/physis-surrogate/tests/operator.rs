//! The learned operator: basis round trip, analytic gradient, and a training run
//! that is small enough to keep this file fast.

use physis_surrogate::data::{Dataset, Rng, Solver, smooth_field};
use physis_surrogate::regime::Regime;
use physis_surrogate::spectral::{SpectralBasis, SpectralOperator};
use physis_surrogate::train::{TrainConfig, train};
use physis_surrogate::{Field, Surrogate};

const NX: usize = 16;
const NY: usize = 16;
const K_BAND: usize = 4;

fn small_operator() -> (SpectralOperator, Dataset) {
    let solver = Solver::diffusion(NX, NY, 1.0, 1.0e-3);
    let regime = Regime::standard(NX, NY, K_BAND);
    let dataset = Dataset::generate(&solver, &regime, K_BAND, 6, 3, 7).unwrap();
    let basis = SpectralBasis::new(NX, NY, K_BAND).unwrap();
    (SpectralOperator::new(basis, regime), dataset)
}

#[test]
fn the_basis_round_trips_a_field() {
    let basis = SpectralBasis::new(NX, NY, K_BAND).unwrap();
    let mut rng = Rng::new(11);
    let field = smooth_field(NX, NY, 3, &mut rng);
    let coefs = basis.analysis(&field);
    let back = basis.synthesis(&coefs);
    assert!(back.distance(&field) < 1e-12);
}

#[test]
fn parseval_holds_for_the_coefficients() {
    let basis = SpectralBasis::new(NX, NY, K_BAND).unwrap();
    let mut rng = Rng::new(12);
    let field = smooth_field(NX, NY, 3, &mut rng);
    let coefs = basis.analysis(&field);
    let field_norm = field.l2();
    let coef_norm = coefs.iter().map(|c| c * c).sum::<f64>().sqrt();
    assert!((field_norm - coef_norm).abs() < 1e-10 * field_norm);
}

#[test]
fn an_in_band_field_has_no_tail_energy() {
    let basis = SpectralBasis::new(NX, NY, K_BAND).unwrap();
    let mut rng = Rng::new(13);
    let field = smooth_field(NX, NY, K_BAND, &mut rng);
    let coefs = basis.analysis(&field);
    assert!(basis.tail_fraction(&coefs) < 1e-20);
}

#[test]
fn multipliers_cannot_amplify() {
    let (mut operator, _) = small_operator();
    operator.set_params(vec![1.0e6; operator.params().len()]);
    for index in 0..operator.params().len() {
        let (p, q) = operator.basis().mode_of(index);
        assert!(operator.multiplier(p, q).unwrap().abs() < 1.0);
    }
    operator.set_params(vec![-1.0e6; operator.params().len()]);
    for index in 0..operator.params().len() {
        let (p, q) = operator.basis().mode_of(index);
        assert!(operator.multiplier(p, q).unwrap().abs() < 1.0);
    }
}

#[test]
fn the_analytic_gradient_matches_central_differences() {
    let (mut operator, dataset) = small_operator();
    // Start far from the optimum so every residual is non-trivial and the
    // finite difference is measured against a loss of order its own scale.
    operator.set_params(vec![0.5; operator.params().len()]);
    let pairs = operator.prepare(&dataset.train);
    let (_, analytic) = operator.measure(&pairs);

    let step = 1e-4;
    let mut finite = Vec::with_capacity(analytic.len());
    for index in 0..analytic.len() {
        let mut params = operator.params().to_vec();
        params[index] += step;
        operator.set_params(params.clone());
        let plus = operator.loss(&dataset.train);
        params[index] -= 2.0 * step;
        operator.set_params(params);
        let minus = operator.loss(&dataset.train);
        finite.push((plus - minus) / (2.0 * step));
    }

    for (index, (&fast, &slow)) in analytic.iter().zip(&finite).enumerate() {
        let scale = fast.abs().max(slow.abs()).max(1e-12);
        assert!(
            (fast - slow).abs() <= 2e-4 * scale,
            "mode {index}: analytic {fast:e} vs finite {slow:e}"
        );
    }
}

#[test]
fn gradient_descent_reduces_the_loss() {
    let (mut operator, dataset) = small_operator();
    let report = train(
        &mut operator,
        &dataset.train,
        &TrainConfig {
            iterations: 300,
            learning_rate: 6.0,
        },
    );
    println!(
        "loss {:e} -> {:e} grad {:e}",
        report.initial_loss, report.final_loss, report.final_gradient_norm
    );
    assert!(report.final_loss < 0.5 * report.initial_loss);
    assert_eq!(report.loss_history.len(), 301);
    assert!(report.final_gradient_norm < 1.0e-3);
    let worst = dataset
        .held_out
        .iter()
        .map(|sample| operator.apply(&sample.input).relative_error(&sample.output))
        .fold(0.0_f64, f64::max);
    assert!(worst < 0.05, "held-out error on the small setup: {worst:e}");
}

#[test]
fn the_operator_rejects_states_outside_its_regime() {
    let (operator, dataset) = small_operator();
    let good = &dataset.held_out[0].input;
    assert!(operator.step(good).is_ok());
    let mut shifted = Field::zeros(NX, NY);
    for j in 0..NY {
        for i in 0..NX {
            shifted.set(i, j, good.get(i, j) + 0.4);
        }
    }
    assert!(operator.step(&shifted).is_err());
}
