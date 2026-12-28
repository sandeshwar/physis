//! Analytic and conservation checks for the optional diffusion stencil.
use physis_equations::{DiffusionScheme::LimitedFourthOrder, Program, compile, run};
use physis_syntax::parse;
use std::f64::consts::PI;

fn model(source: &str, n: Option<usize>) -> Program {
    compile(&parse(source).unwrap(), n).unwrap()
}

const COSINE: &str = r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field u : Scalar<1> @Cell over Plate = 1 + cos(3.141592653589793 * x[0] / 1<m>)
law Spread() over Plate { d/dt(u) == div(0.1<m²/s> * grad(u)) }
solve Relax for 0.2<s> { timestep: local_cfl(max_courant: 0.2) }
"#;

#[test]
fn smooth_no_flux_mode_converges_at_fourth_order() {
    // cos(pi*x) satisfies the insulated boundaries. Halving h quarters the
    // CFL step, so the second-order time error also decreases by 16.
    let error = |n| {
        let p = model(COSINE, Some(n)).with_diffusion_scheme(LimitedFourthOrder);
        let s = run(&p, None, |_, _, _| Ok(())).unwrap();
        let decay = (-0.1 * PI * PI * 0.2).exp();
        s.values[0]
            .iter()
            .enumerate()
            .map(|(i, &u)| {
                let x = ((i % n) as f64 + 0.5) / n as f64;
                (u - (1.0 + decay * (PI * x).cos())).abs()
            })
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (error(8), error(16));
    println!("Maximum error at 8 and 16 cells per side: {coarse:.6e} and {fine:.6e}");
    assert!(fine < 4e-6 && fine < coarse / 14.0, "{coarse} -> {fine}");
}

#[test]
fn limited_diffusion_improves_the_planar_front_speed_at_64_cells() {
    // Freeze the recovery field at zero. The resulting cubic reaction has
    // the exact front u=1/(1+exp((x+3-c*t)/0.2)), c=(1-2*0.08)/0.2.
    // Both ends stay over 40 front widths from the center throughout.
    let p = model(
        r#"
domain Strip : Volume2D<m> [box: (-12..12, 0..0.375), adaptive: 0.375<m>..0.375<m>, boundary: no_flux]
field u : Scalar<1> @Cell over Strip = 1 / (1 + exp((x[0] + 3<m>) / 0.2<m>))
law Front() over Strip {
    d/dt(u) == div(1<m²/s> * grad(u)) + u * (1 - u) * (u - 0.08) / 0.02<s>
}
solve Advance for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
        None,
    );
    assert_eq!(p.grid().shape, [64, 1, 1]);
    // With unit jump, the change in area under the front measures its
    // displacement without rounding its position to the nearest cell.
    let speed = |p: &Program| {
        let s = run(p, None, |_, _, _| Ok(())).unwrap();
        let [dx, dy, _] = p.grid().spacing;
        (s.values[0].iter().sum::<f64>() * dx - s.initial_integrals[0] / dy) / s.time
    };
    let baseline = speed(&p);
    let limited = speed(&p.with_diffusion_scheme(LimitedFourthOrder));
    let error = (limited - 4.2).abs();
    println!("Planar speed in m/s: {baseline:.8} (baseline), {limited:.8} (limited), 4.2 (exact)");
    assert!(
        error < 0.02 * 4.2 && error < (baseline - 4.2).abs(),
        "expected 4.2 m/s, got {baseline} (baseline), {limited} (limited)"
    );
}

#[test]
fn sharp_corner_pulse_stays_bounded_and_conservative_at_unit_cfl() {
    // A single occupied cell touches all three boundaries.
    for boundary in ["periodic", "no_flux"] {
        let source = format!(
            r#"
domain Cube : Volume3D<m> [box: (0..1, 0..1, 0..1), boundary: {boundary}]
field u : Scalar<1> @Cell over Cube = max(0, 2.5 - 8 * (x[0] + x[1] + x[2]) / 1<m>)
law Spread() over Cube {{ d/dt(u) == div(1<m²/s> * grad(u)) }}
solve Relax for 0.025<s> {{ timestep: local_cfl(max_courant: 1) }}
"#
        );
        let p = model(&source, Some(8)).with_diffusion_scheme(LimitedFourthOrder);
        let s = run(&p, None, |step, _, fields| {
            let u = &fields[0];
            assert!(
                u.iter().all(|v| (0.0..=1.0).contains(v)),
                "{boundary} step {step}"
            );
            assert!(
                (u.iter().sum::<f64>() - 1.0).abs() < 1e-12,
                "{boundary} step {step}"
            );
            Ok(())
        })
        .unwrap();
        assert!((s.max_courant - 1.0).abs() < 1e-13);
        let u = &s.values[0];
        assert!(u[1] > 0.0);
        if boundary == "periodic" {
            assert!((u[1] - u[7]).abs() < 1e-13);
        } else {
            assert!(u[1] > u[7]);
        }
    }
}

#[test]
fn fixed_steps_respect_the_larger_limited_face_rate() {
    // h=1/8 and D=0.1 give dt_max=39.0625 ms, reduced to 29.296875 ms
    // when the limiter permits a face coefficient of 4/3.
    let source = COSINE.replace("local_cfl(max_courant: 0.2)", "fixed(dt: 35<ms>)");
    let p = model(&source, Some(8));
    run(&p, None, |_, _, _| Ok(())).unwrap();
    let limited = p.with_diffusion_scheme(LimitedFourthOrder);
    let err = run(&limited, None, |_, _, _| unreachable!()).unwrap_err();
    assert!(err.contains("CFL"), "{err}");
}

#[test]
fn variable_capacity_keeps_the_two_point_flux_and_step_size() {
    let p = model(
        include_str!("../../../examples/equations/heat_3d.phys"),
        Some(8),
    );
    let original = run(&p, None, |_, _, _| Ok(())).unwrap();
    let limited = p.with_diffusion_scheme(LimitedFourthOrder);
    let result = run(&limited, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(result.steps, original.steps);
    assert_eq!(result.values, original.values);
}
