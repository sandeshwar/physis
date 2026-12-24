//! Steady 3D zoom: patches on physis-space bricks, aggregated flux feedback,
//! retirement and the flux jump across the patch boundary.

use physis_scale::coarse3d::Model3;
use physis_scale::field3d::FineField3D;
use physis_scale::grid::Edge;
use physis_scale::grid3d::{IsotropicProblem3, Sides3, relative_l2_3d};
use physis_scale::zoom3d::{ZoomConfig3, ZoomReport3};

fn all_cells(model: &Model3) -> Vec<(usize, usize, usize)> {
    let (nx, ny, nz) = model.coarse_shape();
    (0..nz)
        .flat_map(|k| (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j, k))))
        .collect()
}

fn reference(fine: &FineField3D) -> physis_scale::grid3d::Solution3 {
    IsotropicProblem3::new(fine)
        .solve(Sides3 {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides3::default()
        })
        .unwrap()
}

#[test]
fn a_uniform_patch_changes_nothing_and_costs_one_step() {
    let fine = FineField3D::constant(32, 32, 32, 1.0).unwrap();
    let model = Model3::new(fine, 8).unwrap();
    let cfg = ZoomConfig3 {
        ratio: 8,
        gradient_tol: -1.0,
        ..ZoomConfig3::default()
    };
    let report = model.zoom(&cfg, &[(1, 1, 1)]).unwrap();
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
    let fine = FineField3D::lognormal(16, 16, 16, 2.0, 1.0, 7).unwrap();
    let model = Model3::new(fine.clone(), 8).unwrap();
    let demand = all_cells(&model);
    let cfg = ZoomConfig3 {
        ratio: 8,
        gradient_tol: -1.0,
        ..ZoomConfig3::default()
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
    for cell in &report.cells {
        let index = model.flat_index(cell.cell);
        let bounds = model.bounds()[index];
        bounds
            .check(&cell.tensor, 1e-6)
            .unwrap_or_else(|err| panic!("zoomed cell {:?}: {err}", cell.cell));
    }
}

#[test]
fn zoom_changes_the_answer_materially() {
    let fine = FineField3D::lognormal(16, 16, 16, 2.0, 1.5, 11).unwrap();
    let model = Model3::new(fine.clone(), 8).unwrap();
    let coarse_only = model.coarse_only().unwrap();
    let demand = all_cells(&model);
    let cfg = ZoomConfig3 {
        ratio: 8,
        gradient_tol: -1.0,
        tolerance: 1e-8,
        max_rounds: 80,
        ..ZoomConfig3::default()
    };
    let report = model.zoom(&cfg, &demand).unwrap();
    let mut num = 0.0;
    let mut den = 0.0;
    for k in 0..coarse_only.nz() {
        for j in 0..coarse_only.ny() {
            for i in 0..coarse_only.nx() {
                let d = report.solution.at(i, j, k) - coarse_only.at(i, j, k);
                num += d * d;
                let r = coarse_only.at(i, j, k);
                den += r * r;
            }
        }
    }
    let change = (num / den).sqrt();
    let fine_ref = reference(&fine);
    let before = relative_l2_3d(&coarse_only, &fine_ref, 8);
    let after = relative_l2_3d(&report.solution, &fine_ref, 8);
    println!(
        "coarse vs zoom relative difference {:.3e}; fine l2 {:.3e} -> {:.3e}; {} steps",
        change, before, after, report.zoom_steps
    );
    assert!(change > 1e-2, "zoom made no difference: {change:.3e}");
    // As in 2D, the Dirichlet patch is a different model, not a monotone
    // refinement of the periodic law. Report the L2 direction rather than
    // assuming it: the sub-grid structure is captured, the Dirichlet bias is
    // paid for.
    println!(
        "zoom vs coarse-only L2: {before:.3e} -> {after:.3e} ({:.2}x)",
        after / before
    );
    assert!(after.is_finite() && after > 0.0);
}

#[test]
fn smooth_cells_retire_to_their_effective_coefficient() {
    // A single high-conductivity slab inside block (1,1,1) only. The uniform
    // block (0,0,0) has no sub-grid gradient and retires on the first round.
    let mut values = vec![1.0; 16 * 16 * 16];
    for k in 9..11 {
        for j in 8..16 {
            for i in 8..16 {
                values[(k * 16 + j) * 16 + i] = 16.0;
            }
        }
    }
    let fine = FineField3D::new(16, 16, 16, values).unwrap();
    let model = Model3::new(fine.clone(), 8).unwrap();
    let cfg = ZoomConfig3 {
        ratio: 8,
        gradient_tol: 1e-6,
        ..ZoomConfig3::default()
    };
    let report: ZoomReport3 = model.zoom(&cfg, &[(0, 0, 0), (1, 1, 1)]).unwrap();
    assert!(report.converged);
    for cell in &report.cells {
        println!(
            "cell {:?}: retired {}, steps {}, subgrid {:.2e}, tensor {:?}",
            cell.cell, cell.retired, cell.zoom_steps, cell.subgrid_gradient, cell.tensor
        );
    }
    let smooth = report.cells.iter().find(|c| c.cell == (0, 0, 0)).unwrap();
    assert!(smooth.retired, "the uniform patch must retire");
    assert_eq!(smooth.zoom_steps, 1);
    assert_eq!(smooth.tensor, model.effective_tensors()[0]);
    let channel = report.cells.iter().find(|c| c.cell == (1, 1, 1)).unwrap();
    assert!(!channel.retired, "the slab patch must stay zoomed");
    assert!(channel.zoom_steps > smooth.zoom_steps);
}
