//! Unsteady 3D zoom: patch lifetimes, conservation at the seam, accuracy
//! against the fully fine reference, and the cost accounting.
//!
//! The fixture is a unit cube with insulated walls holding a hot source in a
//! heterogeneous conductivity, so the only thing that moves the field is
//! diffusion: the total heat is an invariant and every number here is measured
//! over steps that include patch creation and retirement.

use physis_scale::field3d::FineField3D;
use physis_scale::runtime3d::{
    FineRun3, RunReport3, Runtime3, RuntimeConfig3, fine_reference3d, relative_l2_3d,
};

/// Structural and conservation fixture: 3x3x3 coarse cells.
const N: usize = 24;
/// Accuracy fixture: 4x4x4 coarse cells, so the coarse field has room to
/// evolve before the block-averaging error of the initial condition dominates.
const ACC_N: usize = 32;
const RATIO: usize = 8;
const DT: f64 = 2e-2;
const CN: usize = N / RATIO;
const CELLS: usize = CN * CN * CN;

/// Random medium with block-scale structure: `k` spans about `0.01 .. 90`
/// over a correlation length of two fine cells.
fn heterogeneous(n: usize) -> FineField3D {
    FineField3D::lognormal(n, n, n, 2.0, 1.5, 7).unwrap()
}

/// A high-conductivity horizontal slab of Gaussian profile at `centre`.
fn vein(n: usize, centre: f64, contrast: f64, width: f64) -> FineField3D {
    FineField3D::from_fn(n, n, n, |_x, _y, z| {
        1.0 + (contrast - 1.0) * (-((z - centre) / width).powi(2)).exp()
    })
    .unwrap()
}

/// A low-conductivity horizontal barrier at `centre`.
fn barrier(n: usize, centre: f64) -> FineField3D {
    FineField3D::from_fn(
        n,
        n,
        n,
        |_x, _y, z| {
            if (z - centre).abs() < 0.05 { 0.05 } else { 1.0 }
        },
    )
    .unwrap()
}

/// Unit cube, hot sphere of radius `0.2` at the centre, cold elsewhere.
fn hot_sphere(n: usize) -> Vec<f64> {
    (0..n * n * n)
        .map(|p| {
            let i = (p % n) as f64 / n as f64 + 0.5 / n as f64;
            let j = ((p / n) % n) as f64 / n as f64 + 0.5 / n as f64;
            let k = (p / (n * n)) as f64 / n as f64 + 0.5 / n as f64;
            if (i - 0.5).hypot(j - 0.5).hypot(k - 0.5) < 0.2 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Smooth Gaussian hot blob at the centre. A smooth initial condition keeps the
/// block-averaging error in the initial data small so the comparison measures
/// the evolution law rather than the projection of the initial condition.
fn hot_blob(n: usize) -> Vec<f64> {
    (0..n * n * n)
        .map(|p| {
            let i = (p % n) as f64 / n as f64 + 0.5 / n as f64;
            let j = ((p / n) % n) as f64 / n as f64 + 0.5 / n as f64;
            let k = (p / (n * n)) as f64 / n as f64 + 0.5 / n as f64;
            let r2 = (i - 0.5).powi(2) + (j - 0.5).powi(2) + (k - 0.5).powi(2);
            (-r2 / (2.0 * 0.16 * 0.16)).exp()
        })
        .collect()
}

fn config() -> RuntimeConfig3 {
    RuntimeConfig3 {
        ratio: RATIO,
        dt: DT,
        create_tol: 0.15,
        retire_tol: 0.03,
        ..RuntimeConfig3::default()
    }
}

fn abs_l2(n: usize, coarse: &[f64], reference: &[f64]) -> f64 {
    let ratio = RATIO;
    let cn = n / ratio;
    let mut num = 0.0;
    for ck in 0..cn {
        for cj in 0..cn {
            for ci in 0..cn {
                let mut mean = 0.0;
                for k in ck * ratio..(ck + 1) * ratio {
                    for j in cj * ratio..(cj + 1) * ratio {
                        for i in ci * ratio..(ci + 1) * ratio {
                            mean += reference[(k * n + j) * n + i];
                        }
                    }
                }
                mean /= (ratio * ratio * ratio) as f64;
                let d = coarse[(ck * cn + cj) * cn + ci] - mean;
                num += d * d;
            }
        }
    }
    (num / (cn * cn * cn) as f64).sqrt()
}

/// Runs the coarse-only baseline: the same runtime with patches disabled.
fn coarse_only(k: &FineField3D, initial: &[f64], steps: usize) -> RunReport3 {
    let mut runtime = Runtime3::new(
        k.clone(),
        initial.to_vec(),
        RuntimeConfig3 {
            dt: DT,
            ..RuntimeConfig3::coarse_only3(RATIO)
        },
    )
    .unwrap();
    runtime.run(steps).unwrap()
}

fn zoomed(k: &FineField3D, initial: &[f64], steps: usize) -> RunReport3 {
    let mut runtime = Runtime3::new(k.clone(), initial.to_vec(), config()).unwrap();
    runtime.run(steps).unwrap()
}

/// Zoom, coarse law and fully fine solve of one fixture at the same horizon.
fn compare(label: &str, k: &FineField3D, initial: &[f64], n: usize, steps: usize) -> (f64, f64) {
    let fine: FineRun3 = fine_reference3d(k, initial, DT, steps, 1e-10).unwrap();
    let report = zoomed(k, initial, steps);
    let baseline = coarse_only(k, initial, steps);
    let zoom_abs = abs_l2(n, &report.final_state, &fine.values);
    let coarse_abs = abs_l2(n, &baseline.final_state, &fine.values);
    let zoom_rel = relative_l2_3d(&report.final_state, &fine.values, (n, n, n), RATIO);
    let coarse_rel = relative_l2_3d(&baseline.final_state, &fine.values, (n, n, n), RATIO);
    println!(
        "{label}: L2 vs fine zoom {zoom_abs:.3e}, coarse {coarse_abs:.3e} \
         (ratio {:.2}x); block-mean relative zoom {zoom_rel:.3e}, coarse {coarse_rel:.3e}; \
         peak {} patches, {} solves",
        coarse_abs / zoom_abs,
        report.peak_live(),
        report.patch_solves
    );
    (zoom_abs, coarse_abs)
}

#[test]
fn uniform_medium_makes_the_patch_a_no_op() {
    // A homogeneous block has nothing finer to say: the patch's aggregated flux
    // reproduces `2 k (u_P - w)` exactly, so its conductance override equals the
    // upscaled `k` and the zoomed field is the coarse field bit for bit.
    let k = FineField3D::constant(N, N, N, 1.0).unwrap();
    let initial = hot_sphere(N);
    let report = zoomed(&k, &initial, 20);
    let baseline = coarse_only(&k, &initial, 20);
    let diff: f64 = report
        .final_state
        .iter()
        .zip(&baseline.final_state)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let scale: f64 = baseline
        .final_state
        .iter()
        .map(|a| a * a)
        .sum::<f64>()
        .sqrt();
    println!(
        "uniform: relative difference from the coarse-only field {:.3e}, \
         {} created, {} retired, {} solves",
        diff / scale,
        report.created(),
        report.retired(),
        report.patch_solves
    );
    assert!(report.created() > 0, "the hot sphere must spawn patches");
    assert!(
        diff / scale < 1e-12,
        "a homogeneous block must not change the law: {:.3e}",
        diff / scale
    );
}

#[test]
fn energy_is_conserved_across_create_and_retire_events() {
    // 200 insulated steps. Heat can only move between coarse cells, so the total
    // is an invariant; the seam may not leak, and creation and retirement may
    // not add or remove heat either.
    let k = heterogeneous(N);
    let initial = hot_sphere(N);
    let report = zoomed(&k, &initial, 200);
    let initial_energy = report.steps[0].energy;
    let mut drift: f64 = 0.0;
    for step in &report.steps {
        drift = drift.max(((step.energy - initial_energy) / initial_energy).abs());
    }
    println!("energy conservation over 200 steps: drift {drift:.3e} relative");
    println!(
        "  {} created, {} retired, peak {} of {} coarse cells, {} patch solves",
        report.created(),
        report.retired(),
        report.peak_live(),
        CELLS,
        report.patch_solves
    );
    assert!(report.created() > 0, "create events must occur");
    assert!(report.retired() > 0, "retire events must occur");
    assert!(
        report.peak_live() > 0,
        "at least one patch must be live at some step"
    );
    assert!(
        drift < 1e-12,
        "total energy must be conserved to 1e-12 relative, measured {drift:.3e}"
    );
    for step in &report.steps {
        if step.created > 0 || step.retired > 0 {
            println!(
                "  step {:3}: created {:2}, retired {:2}, live {:2}",
                step.step, step.created, step.retired, step.live
            );
        }
    }
}

#[test]
fn patches_are_tiles_with_a_retirement_indicator() {
    // The patch is a `physis_space` 3D brick at the level whose side is the
    // scale ratio, and its internal gradient is the quantity compared with
    // `retire_tol`. Both are visible from outside.
    let k = heterogeneous(N);
    let initial = hot_sphere(N);
    let mut runtime = Runtime3::new(k, initial, config()).unwrap();
    for _ in 0..3 {
        runtime.step().unwrap();
    }
    let patches = runtime.patches();
    let cfg = config();
    assert!(
        !patches.is_empty(),
        "the hot sphere must keep patches alive"
    );
    for patch in &patches {
        assert_eq!(patch.side, RATIO);
        assert_eq!(patch.level, 0, "ratio 8 is level 0");
        assert_eq!(patch.key.tile(), [0, 0, 0]);
        assert!(
            patch.gradient > cfg.retire_tol,
            "a live patch must sit above the retirement threshold"
        );
        let index = (patch.cell.2 * CN + patch.cell.1) * CN + patch.cell.0;
        assert!(
            (patch.mean - runtime.state()[index]).abs() < 0.5,
            "the patch refines its own cell, not another"
        );
        assert!(patch.flux.iter().all(|f| f.is_finite()));
    }
    println!(
        "{} live patches, internal gradient {:?}",
        patches.len(),
        patches.iter().map(|p| p.gradient).collect::<Vec<_>>()
    );
}

#[test]
fn patch_counts_are_reported_per_step_and_stay_sparse() {
    let k = heterogeneous(N);
    let initial = hot_sphere(N);
    let report = zoomed(&k, &initial, 200);
    for step in &report.steps {
        assert!(
            step.live * 2 < CELLS,
            "step {} kept {} patches of {} coarse cells; the point is that the \
             patch set is a minority of the lattice",
            step.step,
            step.live,
            CELLS
        );
        assert_eq!(
            step.patch_solves,
            step.live * step.picard_rounds,
            "one patch solve per live patch per coupling round"
        );
    }
    let patch_steps: usize = report.steps.iter().map(|s| s.live).sum();
    println!(
        "patch census: peak {} of {} cells, {} patch-solves over 200 steps \
         ({:.2} per step, {:.2}% of one-per-cell), {} patch-steps",
        report.peak_live(),
        CELLS,
        report.patch_solves,
        report.patch_solves as f64 / report.steps.len() as f64,
        100.0 * report.patch_solves as f64 / (200 * CELLS) as f64,
        patch_steps
    );
    assert!(report.peak_live() > 0 && report.peak_live() < CELLS / 2);
    assert!(report.patch_solves > 0);
    assert!(
        report.patch_solves < 200 * CELLS / 4,
        "patch solves must stay well below a solve per cell per step"
    );
}

#[test]
fn zoom_wins_where_a_vein_crosses_the_thermal_front() {
    // A high-conductivity slab that crosses the edge of the hot region is the
    // regime the local patch resolves: the block's own flux is dominated by a
    // sub-block path the periodic tensor averages away. The slab spans the
    // whole domain, so its macro flux is normal to it at the thermal front.
    let initial = hot_blob(ACC_N);
    let steps = 8;
    let mut ratios = Vec::new();
    for (label, k) in [
        ("slab below the front", vein(ACC_N, 0.36, 5.0, 0.04)),
        ("slab at the centre", vein(ACC_N, 0.50, 5.0, 0.04)),
        ("strong lognormal medium", heterogeneous(ACC_N)),
    ] {
        let (zoom_abs, coarse_abs) = compare(label, &k, &initial, ACC_N, steps);
        assert!(
            zoom_abs < coarse_abs / 1.1,
            "{label}: the zoom must beat the coarse law: {zoom_abs:.3e} \
             vs {coarse_abs:.3e}"
        );
        ratios.push(coarse_abs / zoom_abs);
    }
    println!("winning regimes: zoom is {ratios:?} better than the coarse law");
}

#[test]
fn the_zoom_loses_where_the_periodic_law_already_carries_the_flux() {
    // The regime that fails, measured rather than hidden. The Dirichlet patch
    // overestimates a heterogeneous block's conductivity, so where the periodic
    // harmonic law already resolves the resistance a low-conductivity barrier
    // is over-conducted by the zoom.
    let initial = hot_blob(ACC_N);
    let steps = 8;
    let (zoom_abs, coarse_abs) = compare(
        "low-conductivity barrier",
        &barrier(ACC_N, 0.36),
        &initial,
        ACC_N,
        steps,
    );
    println!(
        "failing regime: barrier zoom/coarse = {:.2}x (zoom loses)",
        zoom_abs / coarse_abs
    );
    assert!(
        zoom_abs > coarse_abs,
        "the documented loss must persist: zoom {zoom_abs:.3e} vs coarse {coarse_abs:.3e}"
    );
    assert!(
        zoom_abs < 2.0 * coarse_abs,
        "the loss must stay bounded: zoom {zoom_abs:.3e} vs coarse {coarse_abs:.3e}"
    );
}

#[test]
fn cost_accounting_patch_solves_against_the_fine_reference() {
    let k = heterogeneous(N);
    let initial = hot_sphere(N);
    let steps = 5;
    let fine = fine_reference3d(&k, &initial, DT, steps, 1e-10).unwrap();
    let report = zoomed(&k, &initial, steps);
    let fine_cells = N * N * N;
    println!(
        "cost over {steps} steps: zoom {} patch solves in {:.3}s + {} coarse solves in {:.3}s, \
         peak {} patches on a {CELLS}-cell lattice; fully fine {} solves of {fine_cells} cells in {:.3}s",
        report.patch_solves,
        report.patch_seconds,
        report.steps.len(),
        report.coarse_seconds,
        report.peak_live(),
        fine.solves,
        fine.seconds
    );
    assert!(report.patch_solves > 0);
    assert!(
        report.patch_solves < fine.solves * fine_cells,
        "the worked patch cells must stay below a fully fine solve"
    );
}

#[test]
fn warm_started_fine_reference_converges_at_tight_tolerance() {
    let k = FineField3D::constant(8, 8, 8, 1.0).unwrap();
    let initial = hot_sphere(8);
    // Tight tolerance with tiny dt (warm start close to the solution) fails if
    // CG normalizes against ||r_0|| instead of ||b||.
    let fine = fine_reference3d(&k, &initial, 1e-7, 4, 1e-12).unwrap();
    assert_eq!(fine.solves, 4);
    assert!(fine.values.iter().all(|v| v.is_finite()));
}

#[test]
fn runtime3_validates_config_initial_and_patch_bounds() {
    let k = FineField3D::constant(8, 8, 8, 1.0).unwrap();
    let valid_initial = vec![1.0; 512];
    for cfg in [
        RuntimeConfig3 {
            create_tol: -1.0,
            ..RuntimeConfig3::default()
        },
        RuntimeConfig3 {
            create_tol: f64::NAN,
            ..RuntimeConfig3::default()
        },
        RuntimeConfig3 {
            retire_tol: -0.1,
            ..RuntimeConfig3::default()
        },
        RuntimeConfig3 {
            retire_tol: f64::INFINITY,
            create_tol: f64::INFINITY,
            ..RuntimeConfig3::default()
        },
    ] {
        assert!(Runtime3::new(k.clone(), valid_initial.clone(), cfg).is_err());
    }
    let mut bad_initial = valid_initial.clone();
    bad_initial[0] = f64::INFINITY;
    assert!(Runtime3::new(k.clone(), bad_initial, RuntimeConfig3::default()).is_err());

    let runtime = Runtime3::new(k, valid_initial, RuntimeConfig3::coarse_only3(8)).unwrap();
    assert_eq!(runtime.patch_values((1, 0, 0)), None);
    assert_eq!(runtime.patch_values((0, 1, 0)), None);
    assert_eq!(runtime.patch_values((0, 0, 1)), None);
}
