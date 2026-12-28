//! The public compiler compiles all vector components into the same solver
//! stages as their coupled scalar fields, preserving source order and units.
use physis_equations::{Program, compile, run};
use physis_syntax::parse;

fn plan(src: &str, n: usize) -> Program {
    compile(&parse(src).unwrap(), Some(n)).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

const GYRO: &str = include_str!("../../../examples/equations/gyro_3d.phys");
const DRIFT: &str = include_str!("../../../examples/equations/thermal_drift_2d.phys");

#[test]
fn uniform_field_rotates_velocity_and_integrates_the_circular_orbit() {
    let p = compile(&parse(GYRO).unwrap(), None).unwrap();
    assert_eq!(p.grid().shape, [1, 1, 1]);
    let result = run(&p, None, |_, _, _| Ok(())).unwrap();
    for (field, expected) in result.values.iter().zip([0., -1., 0., 1., -1., 0.]) {
        assert!(
            (field[0] - expected).abs() < 3e-7,
            "{field:?} vs {expected}"
        );
    }
}

#[test]
fn vector_diffusion_and_scalar_drift_are_bidirectionally_coupled() {
    let p = plan(DRIFT, 12);
    assert_eq!(
        p.fields()
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["drift[0]", "drift[1]", "excess"]
    );
    assert_eq!(p.evolved().collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(p.operators(1).collect::<Vec<_>>(), ["diffusion", "source"]);
    assert_eq!(
        p.operators(2).collect::<Vec<_>>(),
        ["advection", "diffusion"]
    );
    let result = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert!(result.values[0].iter().all(|u| *u == 0.));
    assert!(result.values[1][0] > result.values[1][72]);
    // A positive vertical velocity shifts the initially symmetric thermal wave.
    assert!(result.values[2][24] > result.values[2][108]);
}

const SWEEP: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
field u : Vector<cm/s> @Edge over Sheet = (0, 0)
field heat : Scalar<K> @Cell over Sheet = x[0] * 1<K/m>
law Accelerate() over Sheet {
    d/dt(u) == (100, 0)<cm/s²>
    d/dt(heat) == -div(u * heat)
}
solve Test for 1<s> { timestep: fixed(dt: 0.25<s>) }
"#;

#[test]
fn conservative_transport_uses_predicted_velocity_in_stage_two() {
    let p = plan(SWEEP, 4);
    let state = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
    assert_eq!(state.values[0], vec![0.25; 16]);
    // First stage sees no motion. The second has u dt / dx = 0.25.
    assert_eq!(state.values[2][0], 0.125 + 0.5 * 0.25 * (0.875 - 0.125));
    assert_eq!(state.values[2].iter().sum::<f64>(), 8.);
    let reversed = SWEEP.replace(
        "d/dt(u) == (100, 0)<cm/s²>\n    d/dt(heat) == -div(u * heat)",
        "d/dt(heat) == -div(u * heat)\n    d/dt(u) == (100, 0)<cm/s²>",
    );
    assert_eq!(
        state.values,
        run(&plan(&reversed, 4), Some(1), |_, _, _| Ok(()))
            .unwrap()
            .values
    );
}

#[test]
fn unsafe_predicted_velocity_rejects_fixed_step_before_any_observation() {
    let p = plan(&SWEEP.replace("100, 0", "1000, 0"), 4);
    let err = run(&p, Some(1), |_, _, _| panic!("rejected stage leaked")).unwrap_err();
    assert!(err.contains("fixed"), "{err}");
}

#[test]
fn indexed_component_equations_preserve_units_and_allow_indexed_fluxes() {
    let p = plan(
        &SWEEP.replace("(0, 0)", "(25, -10)").replace(
            "d/dt(u) == (100, 0)<cm/s²>",
            "d/dt(u[0]) == div(0.01<m²/s> * grad(u[0]))\n d/dt(u[1]) == -u[1]/1<s>",
        ),
        4,
    );
    let state = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
    assert_eq!(state.values[0], vec![0.25; 16]);
    assert!((state.values[1][0] + 0.078125).abs() < 1e-13);
    assert_eq!(p.fields()[1].unit, "cm/s");
}

#[test]
fn vector_aliases_resolve_before_choosing_state_slots() {
    let p = plan(
        &SWEEP.replace("d/dt(u)", "let speed = u\n    d/dt(speed)"),
        4,
    );
    let state = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
    assert_eq!(state.values[0], vec![0.25; 16]);
}

#[test]
fn constant_prescribed_components_can_still_weight_scalar_derivatives() {
    let src = SWEEP
        .replace("(0, 0)", "(50, 0)")
        .replace("d/dt(u) == (100, 0)<cm/s²>", "")
        .replace(
            "d/dt(heat) == -div(u * heat)",
            "d/dt(u[0] * heat) == 1<K*m/s²>",
        );
    let p = plan(&src, 4);
    assert_eq!(p.fields().len(), 1);
    let state = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
    assert_eq!(state.values[0][0], 0.125 + 0.5);
}

#[test]
fn missing_duplicate_and_out_of_bounds_component_equations_are_errors() {
    for (replacement, expected) in [
        ("d/dt(u[0]) == 0<m/s²>", "missing evolution"),
        ("d/dt(u[2]) == 0<m/s²>", "out of bounds"),
        (
            "d/dt(u) == (0,0)<m/s²>\n d/dt(u[1]) == 0<m/s²>",
            "multiple evolution",
        ),
        ("d/dt(u) == (0, 0, 0)<m/s²>", "2 vector components"),
        ("d/dt(u) == (0,0)<m/s>", "dimension"),
    ] {
        let src = SWEEP.replace("d/dt(u) == (100, 0)<cm/s²>", replacement);
        let error = compile(&parse(&src).unwrap(), Some(4)).unwrap_err();
        assert!(error.message.contains(expected), "{expected} vs {error}");
    }
}
