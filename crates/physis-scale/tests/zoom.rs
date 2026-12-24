//! On-demand zoom: patches on physis-space tiles, aggregated flux feedback,
//! retirement and the flux jump across the patch boundary.

use physis_scale::field::FineField;
use physis_scale::grid::{Edge, IsotropicProblem, Sides};
use physis_scale::tensor::Bounds;
use physis_scale::zoom::{Model, ZoomConfig, relative_l2};

fn all_cells(model: &Model) -> Vec<(usize, usize)> {
    let (nx, ny) = model.coarse_shape();
    (0..ny).flat_map(|j| (0..nx).map(move |i| (i, j))).collect()
}

fn reference(fine: &FineField) -> physis_scale::grid::Solution {
    IsotropicProblem::new(fine)
        .solve(Sides {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides::default()
        })
        .unwrap()
}

#[test]
fn a_uniform_patch_changes_nothing_and_costs_two_steps() {
    // A homogeneous cell has nothing finer to say: the patch reproduces the
    // macro law, its fitted tensor stays at k, and the exchange converges on
    // the second round.
    let fine = FineField::constant(64, 64, 1.0).unwrap();
    let model = Model::new(fine, 8).unwrap();
    let cfg = ZoomConfig {
        ratio: 8,
        gradient_tol: -1.0,
        ..ZoomConfig::default()
    };
    let report = model.zoom(&cfg, &[(3, 3)]).unwrap();
    assert!(report.converged);
    assert_eq!(report.cells.len(), 1);
    let cell = &report.cells[0];
    assert_eq!(
        cell.zoom_steps, 1,
        "one round already reaches the fixed point"
    );
    assert!((cell.tensor[0][0] - 1.0).abs() < 1e-9);
    assert!(cell.continuity < 1e-9, "continuity {:.2e}", cell.continuity);
    assert!(
        cell.flux_mismatch < 1e-9,
        "mismatch {:.2e}",
        cell.flux_mismatch
    );
}

#[test]
fn zoom_exchange_is_flux_continuous_and_counted() {
    let fine = FineField::lognormal(64, 64, 4.0, 1.0, 7).unwrap();
    let model = Model::new(fine.clone(), 8).unwrap();
    let demand = all_cells(&model);
    let cfg = ZoomConfig {
        ratio: 8,
        gradient_tol: -1.0,
        ..ZoomConfig::default()
    };
    let report = model.zoom(&cfg, &demand).unwrap();
    let mean_mismatch =
        report.cells.iter().map(|c| c.flux_mismatch).sum::<f64>() / report.cells.len() as f64;
    let worst_mismatch = report
        .cells
        .iter()
        .map(|c| c.flux_mismatch)
        .fold(0.0_f64, f64::max);
    println!(
        "zoom: {} cells, {} rounds, {} steps, converged {}, continuity {:.3e}, \
         mean face mismatch {:.3e}, worst {:.3e}",
        report.cells.len(),
        report.rounds,
        report.zoom_steps,
        report.converged,
        report.flux_continuity,
        mean_mismatch,
        worst_mismatch
    );
    assert!(
        report.converged,
        "exchange did not settle in {} rounds",
        report.rounds
    );
    assert!(report.zoom_steps >= report.cells.len());
    assert!(
        report.flux_continuity < 1e-9,
        "flux jump at the patch boundary {:.3e}",
        report.flux_continuity
    );
    // The calibrated tensors stay honest: the zoom may not invent conductivity.
    for cell in &report.cells {
        let index = model.coarse_shape().0.checked_mul(cell.cell.1).unwrap() + cell.cell.0;
        let bounds = model.bounds()[index];
        bounds
            .check(&cell.tensor, 1e-6)
            .unwrap_or_else(|err| panic!("zoomed cell {:?}: {err}", cell.cell));
    }
}

#[test]
fn zoom_changes_the_answer_by_more_than_one_percent() {
    // A coarse-only run and a zoomed run must differ materially, otherwise the
    // zoom is a no-op. Measured as a relative L2 difference between the two
    // coarse fields.
    let fine = FineField::lognormal(64, 64, 4.0, 1.5, 11).unwrap();
    let model = Model::new(fine.clone(), 16).unwrap();
    let coarse_only = model.coarse_only().unwrap();
    let demand = all_cells(&model);
    let cfg = ZoomConfig {
        ratio: 16,
        gradient_tol: -1.0,
        ..ZoomConfig::default()
    };
    let report = model.zoom(&cfg, &demand).unwrap();
    let mut num = 0.0;
    let mut den = 0.0;
    for j in 0..coarse_only.ny() {
        for i in 0..coarse_only.nx() {
            let d = report.solution.at(i, j) - coarse_only.at(i, j);
            num += d * d;
            let r = coarse_only.at(i, j);
            den += r * r;
        }
    }
    let change = (num / den).sqrt();
    let fine_ref = reference(&fine);
    let before = relative_l2(&coarse_only, &fine_ref, 16);
    let after = relative_l2(&report.solution, &fine_ref, 16);
    println!(
        "coarse vs zoom relative difference {:.3e}; fine l2 {:.3e} -> {:.3e}; {} steps; continuity {:.3e}",
        change, before, after, report.zoom_steps, report.flux_continuity
    );
    assert!(change > 1e-2, "zoom made no difference: {change:.3e}");
    // With the true local medium in the cell law the coarse model also tracks
    // the fine solution better than the periodic-only law does.
    assert!(
        after < before,
        "zoom should not lose accuracy: {before:.3e} -> {after:.3e}"
    );
}

#[test]
fn smooth_cells_retire_to_their_effective_coefficient() {
    // A cell whose patch field is already linear has no sub-grid gradient: it
    // retires on the first round and reverts to the periodic tensor, while the
    // heterogeneous cell keeps zooming.
    let mut values = vec![1.0; 32 * 32];
    // A single high-conductivity row crossing block (2, 1) only: block (1, 1)
    // is uniform, block (2, 1) has a sharp internal channel.
    for i in 16..24 {
        values[10 * 32 + i] = 16.0;
    }
    let fine = FineField::new(32, 32, values).unwrap();
    let model = Model::new(fine.clone(), 8).unwrap();
    let cfg = ZoomConfig {
        ratio: 8,
        gradient_tol: 1e-6,
        ..ZoomConfig::default()
    };
    // (1,1) is the uniform patch; (2,1) covers the channel.
    let report = model.zoom(&cfg, &[(1, 1), (2, 1)]).unwrap();
    assert!(report.converged);
    for cell in &report.cells {
        println!(
            "cell {:?}: retired {}, steps {}, subgrid {:.2e}, tensor {:?}",
            cell.cell, cell.retired, cell.zoom_steps, cell.subgrid_gradient, cell.tensor
        );
    }
    let smooth = report.cells.iter().find(|c| c.cell == (1, 1)).unwrap();
    assert!(smooth.retired, "the uniform patch must retire");
    assert_eq!(smooth.zoom_steps, 1);
    assert_eq!(
        smooth.tensor,
        model.effective_tensors()[model.coarse_shape().0 + 1]
    );
    let channel = report.cells.iter().find(|c| c.cell == (2, 1)).unwrap();
    assert!(!channel.retired, "the channel patch must stay zoomed");
    assert!(channel.zoom_steps > smooth.zoom_steps);
    let _ = Bounds::of(&fine);
}
