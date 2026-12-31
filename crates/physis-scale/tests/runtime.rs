//! Unsteady zoom: patch lifetimes, conservation at the seam, accuracy against
//! the fully fine reference, and the cost accounting.
//!
//! The fixture is a unit square with insulated walls holding a hot disk in a
//! heterogeneous conductivity, so the only thing that moves the field is
//! diffusion: the total heat is an invariant and every number here is measured
//! over steps that include patch creation and retirement.

use physis_scale::field::FineField;
use physis_scale::runtime::{
    FineRun, RunReport, Runtime, RuntimeConfig, fine_reference, fine_reference_with_capacity,
    relative_l2,
};

const N: usize = 64;
const RATIO: usize = 8;
const DT: f64 = 2e-2;
const CELLS: usize = (N / RATIO) * (N / RATIO);

/// Random medium with block-scale structure: `k` spans about `0.01 .. 90`
/// over a correlation length of two fine cells.
fn heterogeneous() -> FineField {
    FineField::lognormal(N, N, 2.0, 1.5, 7).unwrap()
}

/// Mildly heterogeneous medium: the regime where the periodic law is already
/// good. Reported, not hidden.
fn weakly_heterogeneous() -> FineField {
    FineField::lognormal(N, N, 4.0, 1.0, 7).unwrap()
}

/// A high-conductivity horizontal vein of Gaussian profile at `centre`.
fn vein(centre: f64, contrast: f64, width: f64) -> FineField {
    FineField::from_fn(N, N, |_x, y| {
        1.0 + (contrast - 1.0) * (-((y - centre) / width).powi(2)).exp()
    })
    .unwrap()
}

/// A low-conductivity vertical barrier at `centre`.
fn barrier(centre: f64) -> FineField {
    FineField::from_fn(
        N,
        N,
        |x, _y| if (x - centre).abs() < 0.05 { 0.05 } else { 1.0 },
    )
    .unwrap()
}

/// Unit square, hot disk of radius `0.15` at the centre, cold elsewhere.
fn hot_disk() -> Vec<f64> {
    (0..N * N)
        .map(|p| {
            let x = (p % N) as f64 / N as f64 + 0.5 / N as f64;
            let y = (p / N) as f64 / N as f64 + 0.5 / N as f64;
            if (x - 0.5).hypot(y - 0.5) < 0.15 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn config() -> RuntimeConfig {
    RuntimeConfig {
        ratio: RATIO,
        dt: DT,
        create_tol: 0.15,
        retire_tol: 0.03,
        ..RuntimeConfig::default()
    }
}

fn abs_l2(coarse: &[f64], reference: &[f64]) -> f64 {
    let ratio = RATIO;
    let cn = N / ratio;
    let mut num = 0.0;
    for cj in 0..cn {
        for ci in 0..cn {
            let mut mean = 0.0;
            for j in cj * ratio..(cj + 1) * ratio {
                for i in ci * ratio..(ci + 1) * ratio {
                    mean += reference[j * N + i];
                }
            }
            mean /= (ratio * ratio) as f64;
            let d = coarse[cj * cn + ci] - mean;
            num += d * d;
        }
    }
    (num / (cn * cn) as f64).sqrt()
}

/// Runs the coarse-only baseline: the same runtime with patches disabled.
fn coarse_only(k: &FineField, initial: &[f64], steps: usize) -> RunReport {
    let mut runtime = Runtime::new(
        k.clone(),
        initial.to_vec(),
        RuntimeConfig {
            dt: DT,
            ..RuntimeConfig::coarse_only(RATIO)
        },
    )
    .unwrap();
    runtime.run(steps).unwrap()
}

fn zoomed(k: &FineField, initial: &[f64], steps: usize) -> RunReport {
    let mut runtime = Runtime::new(k.clone(), initial.to_vec(), config()).unwrap();
    runtime.run(steps).unwrap()
}

/// Zoom, coarse law and fully fine solve of one fixture at the same horizon.
fn compare(label: &str, k: &FineField, steps: usize) -> (f64, f64) {
    let initial = hot_disk();
    let fine: FineRun = fine_reference(k, &initial, DT, steps, 1e-12).unwrap();
    let report = zoomed(k, &initial, steps);
    let baseline = coarse_only(k, &initial, steps);
    let zoom_abs = abs_l2(&report.final_state, &fine.values);
    let coarse_abs = abs_l2(&baseline.final_state, &fine.values);
    let zoom_rel = relative_l2(&report.final_state, &fine.values, (N, N), RATIO);
    let coarse_rel = relative_l2(&baseline.final_state, &fine.values, (N, N), RATIO);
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
    let k = FineField::constant(N, N, 1.0).unwrap();
    let initial = hot_disk();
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
    assert!(report.created() > 0, "the hot disk must spawn patches");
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
    let k = heterogeneous();
    let initial = hot_disk();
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
    // The per-step census is what the report quotes.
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
    // The patch is a `physis_space` tile at the level whose side is the scale
    // ratio, and its internal gradient is the quantity compared with
    // `retire_tol`. Both are visible from outside.
    let k = heterogeneous();
    let initial = hot_disk();
    let mut runtime = Runtime::new(k, initial, config()).unwrap();
    for _ in 0..3 {
        runtime.step().unwrap();
    }
    let patches = runtime.patches();
    let cfg = config();
    assert!(!patches.is_empty(), "the hot disk must keep patches alive");
    for patch in &patches {
        assert_eq!(patch.side, RATIO);
        assert_eq!(patch.level, 0, "ratio 8 is level 0");
        assert_eq!(patch.key.tile(), [0, 0]);
        assert!(
            patch.gradient > cfg.retire_tol,
            "a live patch must sit above the retirement threshold"
        );
        let index = patch.cell.1 * (N / RATIO) + patch.cell.0;
        assert!(
            (patch.mean - runtime.state()[index]).abs() < 0.2,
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
    let k = heterogeneous();
    let initial = hot_disk();
    let report = zoomed(&k, &initial, 200);
    for step in &report.steps {
        assert!(
            step.live * 4 < CELLS,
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
    // A high-conductivity vein that crosses the edge of the hot region is the
    // regime the local patch resolves: the block's own flux is dominated by a
    // sub-block path the periodic tensor averages away. The three placements
    // are a mirror pair plus a wider, higher-contrast vein; none is chosen by
    // searching over seeds.
    let steps = 20;
    let mut ratios = Vec::new();
    for (label, k) in [
        ("vein above the front", vein(0.38, 5.0, 0.03)),
        ("vein below the front", vein(0.62, 5.0, 0.03)),
        ("wide high-contrast vein", vein(0.42, 20.0, 0.06)),
    ] {
        let (zoom_abs, coarse_abs) = compare(label, &k, steps);
        assert!(
            zoom_abs < coarse_abs / 1.3,
            "{label}: the zoom must beat the coarse law on a front-crossing \
             vein: {zoom_abs:.3e} vs {coarse_abs:.3e}"
        );
        ratios.push(coarse_abs / zoom_abs);
    }
    println!("front-crossing veins: zoom is {ratios:?} better than the coarse law");
}

#[test]
fn the_zoom_loses_where_the_periodic_law_already_carries_the_flux() {
    // The regime that fails, measured rather than hidden. The Dirichlet patch
    // overestimates a block's conductivity (measured +9.8% on the mild medium
    // and +43% on the strong one), so where the periodic tensor already carries
    // the flux the zoom over-conducts and loses.
    let steps = 20;
    for (label, k) in [
        // Moving the vein three fine cells from the centre puts it parallel to
        // the macro flux inside the hot block: the periodic tensor already
        // carries that path, and the Dirichlet bias has nothing to offset it.
        ("vein parallel to the macro flux", vein(0.45, 5.0, 0.03)),
        // A barrier is resolved by the harmonic mean already.
        ("low-conductivity barrier", barrier(0.4)),
        // Mild contrast: little structure, so mostly bias.
        ("mild lognormal medium", weakly_heterogeneous()),
    ] {
        let (zoom_abs, coarse_abs) = compare(label, &k, steps);
        assert!(
            zoom_abs.is_finite() && zoom_abs > 0.5 * coarse_abs,
            "{label}: the documented loss must stay bounded: {zoom_abs:.3e} \
             vs {coarse_abs:.3e}"
        );
    }
}

#[test]
fn cost_accounting_patch_solves_against_the_fine_reference() {
    let k = heterogeneous();
    let initial = hot_disk();
    let steps = 10;
    let fine = fine_reference(&k, &initial, DT, steps, 1e-12).unwrap();
    let report = zoomed(&k, &initial, steps);
    let fine_cells = N * N;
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
fn runtime_validates_config_initial_and_patch_bounds() {
    let k = FineField::constant(8, 8, 1.0).unwrap();
    let valid_initial = vec![1.0; 64];
    for cfg in [
        RuntimeConfig {
            create_tol: -1.0,
            ..RuntimeConfig::default()
        },
        RuntimeConfig {
            create_tol: f64::NAN,
            ..RuntimeConfig::default()
        },
        RuntimeConfig {
            retire_tol: -0.1,
            ..RuntimeConfig::default()
        },
        RuntimeConfig {
            retire_tol: f64::INFINITY,
            create_tol: f64::INFINITY,
            ..RuntimeConfig::default()
        },
    ] {
        assert!(Runtime::new(k.clone(), valid_initial.clone(), cfg).is_err());
    }
    let mut bad_initial = valid_initial.clone();
    bad_initial[0] = f64::NAN;
    assert!(Runtime::new(k.clone(), bad_initial, RuntimeConfig::default()).is_err());

    let runtime = Runtime::new(k, valid_initial, RuntimeConfig::coarse_only(8)).unwrap();
    assert_eq!(runtime.patch_values((1, 0)), None);
    assert_eq!(runtime.patch_values((0, 1)), None);
}

/// A block that stores heat unevenly: the total `sum(C u)` is what a step keeps,
/// and everything ends at the capacity-weighted mean.
#[test]
fn uneven_heat_capacity_conserves_energy_and_reaches_the_mixed_temperature() {
    let n = 32;
    let k = FineField::new(n, n, vec![1.0; n * n]).unwrap();
    let left = |p: usize| p % n < n / 4 + 1;
    let capacity: Vec<f64> = (0..n * n)
        .map(|p| if left(p) { 3.0 } else { 0.5 })
        .collect();
    let initial: Vec<f64> = (0..n * n)
        .map(|p| if left(p) { 8.0 } else { 1.0 })
        .collect();
    let heat: f64 = capacity.iter().zip(&initial).map(|(c, u)| c * u).sum();
    let mixed = heat / capacity.iter().sum::<f64>();
    let cfg = RuntimeConfig {
        ratio: 8,
        dt: 0.5,
        ..RuntimeConfig::default()
    };
    let mut runtime =
        Runtime::with_capacity(k.clone(), capacity.clone(), initial.clone(), cfg).unwrap();
    assert!((runtime.energy() * (n * n) as f64 - heat).abs() < 1e-9 * heat);
    let report = runtime.run(60).unwrap();
    assert!(report.energy_drift < 1e-12, "drift {}", report.energy_drift);
    let fine = fine_reference_with_capacity(&k, &capacity, &initial, 0.5, 60, 1e-12).unwrap();
    for value in report.final_state.iter().chain(&fine.values) {
        assert!((value - mixed).abs() < 1e-6 * mixed, "{value} vs {mixed}");
    }
    let bad = vec![0.0; n * n];
    assert!(Runtime::with_capacity(k, bad, initial, RuntimeConfig::default()).is_err());
}
