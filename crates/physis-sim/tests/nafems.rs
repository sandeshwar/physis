//! NAFEMS-style target fixtures: closed-form reference solutions checked
//! against the public `physis_sim` APIs (frame, truss, thermoelastic).
//!
//! These are *NAFEMS-style* in spirit — a defined configuration, a hand
//! analytic target value, and a stated tolerance — not official NAFEMS
//! validation cases, and they make no claim of NAFEMS endorsement.
//! Cases that need a continuum pressure or solid-FEM API (e.g. the
//! pressurized thick cylinder / Lamé formulas) are deliberately omitted:
//! `physis-sim` exposes no such public API (and has no dev-dependency on
//! `physis-equations`), so every fixture below uses only what the sim
//! public surface honestly supports.

use physis_sim::frame::{Beam, Frame, Node as FrameNode};
use physis_sim::thermoelastic::BarThermal;
use physis_sim::truss::{Bar, Node as TrussNode, Truss};
use std::f64::consts::PI;

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs()
}

/// Cantilever built from `n` Euler–Bernoulli beam elements along +x.
/// Bending in the x–y plane is governed by `iz` (rotation about z).
fn cantilever(n: usize, length: f64, iz: f64) -> (Vec<FrameNode>, Vec<Beam>) {
    let nodes = (0..=n)
        .map(|i| FrameNode {
            position: [length * i as f64 / n as f64, 0., 0.],
            fixed: [i == 0; 6],
        })
        .collect();
    let beams = (0..n)
        .map(|i| Beam {
            ends: [i, i + 1],
            area: 0.01,
            iy: 2. * iz,
            iz,
            torsion: 2.5 * iz,
            young: 200e9,
            shear: 80e9,
            local_y: [0., 1., 0.],
        })
        .collect();
    (nodes, beams)
}

/// NAFEMS-style target: cantilever end deflection under a tip point load.
///
/// Analytic (Euler–Bernoulli): tip deflection `P*L^3/(3*E*I)` and tip
/// slope `P*L^2/(2*E*I)`. A multi-element frame model must reproduce both
/// within 2% (the prismatic frame element is exact for this problem in
/// practice, so this is a regression guard, not a convergence study).
#[test]
fn nafems_cantilever_beam_end_deflection() {
    let (length, iz, young) = (4.0_f64, 1.6e-5_f64, 200e9_f64);
    let load_y = -500.0_f64;
    let (nodes, beams) = cantilever(8, length, iz);
    let frame = Frame::new(&nodes, &beams).unwrap();
    let mut loads = [[0.; 6]; 9];
    loads[8][1] = load_y;
    let result = frame.analyze(&loads, 1.).unwrap();

    let expected_v = load_y * length.powi(3) / (3. * young * iz);
    let expected_slope = load_y * length.powi(2) / (2. * young * iz);
    let [tip_v, tip_slope] = [result.displacement[8][1], result.displacement[8][5]];
    assert!(
        (tip_v - expected_v).abs() <= 0.02 * expected_v.abs(),
        "tip deflection {tip_v} vs analytic {expected_v}"
    );
    assert!(
        rel_err(tip_slope, expected_slope) <= 0.02,
        "tip slope {tip_slope} vs analytic {expected_slope}"
    );
    let [reaction_y, reaction_mz] = [result.reactions[0][1], result.reactions[0][5]];
    assert!(rel_err(reaction_y, -load_y) < 1e-9, "{reaction_y}");
    assert!(
        rel_err(reaction_mz, -load_y * length) < 1e-9,
        "{reaction_mz}"
    );
}

/// NAFEMS-style target: cantilever column elastic buckling load.
///
/// Analytic: `P_cr = pi^2*E*I/(2L)^2` for the fixed-free column (effective
/// length factor 2). Checked through the frame buckling eigenvalue (the
/// frame "mode"), within 2% on a 16-element model.
#[test]
fn nafems_cantilever_column_buckling_mode() {
    let (length, iz, young) = (4.0_f64, 1.6e-5_f64, 200e9_f64);
    let (nodes, beams) = cantilever(16, length, iz);
    let frame = Frame::new(&nodes, &beams).unwrap();
    let mut loads = [[0.; 6]; 17];
    loads[16][0] = -1e6;
    let buckling = frame.analyze(&loads, 1e5).unwrap().buckling.unwrap();
    let exact = PI.powi(2) * young * iz / (2. * length).powi(2);
    let critical = buckling.factor * 1e6;
    assert!(
        rel_err(critical, exact) <= 0.02,
        "P_cr {critical} vs analytic {exact}"
    );
    let mode = &buckling.mode;
    assert!(
        mode.iter().all(|v| v[1].abs() <= mode[16][1].abs()),
        "fundamental mode peaks at tip"
    );
}

/// NAFEMS-style target: symmetric two-bar truss (bridge) load path.
///
/// Two compression bars carry an apex joint between fixed supports.
/// Prescribing a small downward apex displacement `d` shortens each bar
/// from `L0` to `L'`; the analytic bar stress is `E*(L'-L0)/L0` and the
/// vertical force the bars exert on the apex is `2*|N|*(h-d)/L'`, balanced
/// by an equal and opposite external downward force. Horizontal components
/// cancel by symmetry; each support feels half the vertical load.
#[test]
fn nafems_truss_bridge_load_path_statics() {
    let (half_span, height, drop) = (2.0_f64, 1.5_f64, 0.05_f64);
    let (area, young, density) = (0.002_f64, 200e9_f64, 7800.);
    let fixed = |x: f64, y: f64| TrussNode {
        position: [x, y, 0.],
        velocity: [0.; 3],
        fixed: [true; 3],
        payload: 0.,
    };
    let bar = |ends| Bar {
        ends,
        area,
        young,
        density,
        plasticity: None,
        fatigue: None,
    };
    let mut truss = Truss::new(
        vec![
            fixed(0., 0.),
            fixed(2. * half_span, 0.),
            fixed(half_span, height),
        ],
        vec![bar([0, 2]), bar([2, 1])],
    )
    .unwrap();
    let targets = [
        [0., 0., 0.],
        [2. * half_span, 0., 0.],
        [half_span, height - drop, 0.],
    ];
    truss
        .step_prescribed(0.001, &[[0.; 3]; 3], &targets)
        .unwrap();

    let l0 = (half_span.powi(2) + height.powi(2)).sqrt();
    let l1 = (half_span.powi(2) + (height - drop).powi(2)).sqrt();
    let expected_stress = young * (l1 - l0) / l0;
    let expected_axial = expected_stress * area;
    let sin_theta = (height - drop) / l1;
    for state in truss.states() {
        assert!(
            rel_err(state.stress, expected_stress) < 1e-9,
            "bar stress {} vs analytic {expected_stress}",
            state.stress
        );
    }
    // Bars push the apex up; supports are pushed down/out by half each.
    let apex_up = -2. * expected_axial * sin_theta;
    let (apex, left, right) = (
        truss.internal_forces()[2],
        truss.internal_forces()[0],
        truss.internal_forces()[1],
    );
    assert!(
        rel_err(apex[1], apex_up) < 1e-9,
        "apex vertical {} vs {apex_up}",
        apex[1]
    );
    assert!(
        apex[0].abs() < 1e-6 * apex_up.abs(),
        "horizontal cancellation: {}",
        apex[0]
    );
    assert!(
        rel_err(left[1], -apex_up / 2.) < 1e-9,
        "left support {}",
        left[1]
    );
    assert!(
        rel_err(right[1], -apex_up / 2.) < 1e-9,
        "right support {}",
        right[1]
    );
    assert!(rel_err(left[0], -apex_up * 0.5 / sin_theta * (half_span / l1)) < 1e-9);
}

/// NAFEMS-style target: thermal stress in a fully constrained bar.
///
/// Analytic: `sigma = -E*alpha*delta_T` (compressive on heating) and free
/// expansion `alpha*L*delta_T` at zero stress. Exercised at integration
/// level through the public `thermoelastic::BarThermal` API with values
/// distinct from that module's unit-test fixture (aluminium, not steel).
#[test]
fn nafems_constrained_bar_thermal_stress() {
    let (length, area, young, alpha, delta_t) = (1.5_f64, 2e-3_f64, 70e9_f64, 23e-6_f64, 80_f64);
    let bar = BarThermal::new(length, area, young, alpha).unwrap();

    let expected_stress = -young * alpha * delta_t;
    let stress = bar.constrained_stress(delta_t);
    assert!(
        rel_err(stress, expected_stress) < 1e-12,
        "constrained stress {stress} vs analytic {expected_stress}"
    );
    assert!(stress < 0., "heating a constrained bar compresses it");
    assert!(rel_err(bar.constrained_force(delta_t), expected_stress * area) < 1e-12);

    let (displacement, free_stress) = bar.free_expansion(delta_t);
    assert!(rel_err(displacement, length * alpha * delta_t) < 1e-12);
    assert!(free_stress == 0., "free expansion carries no stress");
    // Cooling reverses the sign: tensile stress under full constraint.
    assert!(bar.constrained_stress(-delta_t) > 0.);
}

/// NAFEMS-style target: small-oscillation (pendulum) frequency.
///
/// A payload mass hangs from a fixed support on a very stiff truss bar
/// (elastic stretch under gravity ~1e-5 of the length, so the bar acts as
/// a rigid pendulum link). For small oscillations the analytic period is
/// `T = 2*pi*sqrt(L/g)` with `g = 9.80665`. The period is measured from
/// linearly interpolated zero crossings of the payload x-coordinate over
/// several swings and must match within 3%.
#[test]
fn nafems_pendulum_small_oscillation_frequency() {
    let (length, gravity) = (1.0_f64, 9.80665_f64);
    let support = TrussNode {
        position: [0., 0., 0.],
        velocity: [0.; 3],
        fixed: [true; 3],
        payload: 0.,
    };
    let bob = TrussNode {
        position: [0., -length, 0.],
        velocity: [0.1, 0., 0.],
        fixed: [false; 3],
        payload: 5.,
    };
    let mut truss = Truss::new(
        vec![support, bob],
        vec![Bar {
            ends: [0, 1],
            area: 1e-4,
            young: 2e10,
            density: 7800.,
            plasticity: None,
            fatigue: None,
        }],
    )
    .unwrap();
    let gravity_force = [0., -truss.masses()[1] * gravity, 0.];
    let dt = 0.2 * truss.dt_limit();
    assert!(dt.is_normal() && dt > 0., "usable stable step");

    let mut crossings = Vec::new();
    let (mut prev_x, mut prev_t) = (truss.nodes()[1].position[0], 0_f64);
    let mut t = 0_f64;
    while crossings.len() < 5 && t < 30. {
        truss.step(dt, &[gravity_force; 2]).unwrap();
        t += dt;
        let x = truss.nodes()[1].position[0];
        if prev_x != 0. && x.signum() != prev_x.signum() {
            let frac = prev_x / (prev_x - x);
            crossings.push(prev_t + frac * dt);
        }
        (prev_x, prev_t) = (x, t);
    }
    assert!(
        crossings.len() >= 5,
        "expected 5 zero crossings, got {}",
        crossings.len()
    );
    // Successive crossings are half a period apart.
    let half_periods: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
    let mean_half = half_periods.iter().sum::<f64>() / half_periods.len() as f64;
    let measured_period = 2. * mean_half;
    let analytic_period = 2. * PI * (length / gravity).sqrt();
    assert!(
        rel_err(measured_period, analytic_period) <= 0.03,
        "period {measured_period} vs analytic {analytic_period} (crossings: {crossings:?})"
    );
    // The stiff link stays near its rest length throughout the swing.
    let swing_length = truss.nodes()[1]
        .position
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        rel_err(swing_length, length) < 0.01,
        "link length {swing_length}"
    );
}
