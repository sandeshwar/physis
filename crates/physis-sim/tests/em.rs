use physis_sim::em::{C, EPSILON_0, Yee};
use std::f64::consts::TAU;

fn near(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{value} differs from {expected}"
    );
}

fn plane_wave_error(n: usize, axis: usize, index: f64) -> f64 {
    let dx = 1. / n as f64;
    let dt = 0.5 * dx / C;
    let speed = C / index;
    let mut dims = [1; 3];
    dims[axis] = n;
    let mut solver = Yee::new(dims, dx, dt).unwrap();
    solver.set_dielectric(|_| index * index).unwrap();
    let electric = (axis + 1) % 3;
    let magnetic = (axis + 2) % 3;
    solver
        .set_fields(
            |p| {
                let mut v = [0.; 3];
                v[electric] = (TAU * p[axis]).sin();
                v
            },
            |p| {
                let mut v = [0.; 3];
                v[magnetic] = (TAU * (p[axis] + speed * dt / 2.)).sin() / speed;
                v
            },
        )
        .unwrap();
    let initial = solver.energy();
    // Integrated over a single transverse cell, area dx².
    near(
        initial / (0.5 * EPSILON_0 * index * index * dx * dx),
        1.,
        0.004,
    );
    for _ in 0..n {
        solver.step().unwrap();
    }
    near(solver.energy() / initial, 1., 2e-14);
    assert_eq!(solver.divergence_norms(), (0., 0.));
    let mut worst = 0_f64;
    for i in 0..n {
        let x = i as f64 * dx;
        let exact = (TAU * (x - speed * solver.time())).sin();
        worst = worst.max((solver.electric()[i][electric] - exact).abs());
    }
    worst
}

#[test]
fn each_axis_carries_light_at_c_over_index_with_second_order_convergence() {
    for axis in 0..3 {
        for n in [1., 1.5] {
            let coarse = plane_wave_error(32, axis, n);
            let fine = plane_wave_error(64, axis, n);
            assert!(
                fine < 0.001 && coarse / fine > 3.85,
                "axis {axis}, index {n}: {coarse} -> {fine}"
            );
        }
    }
}

#[test]
fn three_dimensional_oblique_wave_preserves_gauss_laws_and_energy() {
    // E is polarized along (1,-1,0). B is parallel to (1,1,1) cross E.
    let n = 16;
    let dx = 1. / n as f64;
    let dt = 0.5 * dx / C;
    let mut wave = Yee::new([n; 3], dx, dt).unwrap();
    let speed = 3f64.sqrt() * C;
    wave.set_fields(
        |[x, y, z]| {
            let s = (TAU * (x + y + z)).sin();
            [s, -s, 0.]
        },
        |[x, y, z]| {
            let s = (TAU * (x + y + z + speed * dt / 2.)).sin() / speed;
            [s, s, -2. * s]
        },
    )
    .unwrap();
    let before = wave.energy();
    for _ in 0..n {
        wave.step().unwrap();
    }
    let (div_d, div_b) = wave.divergence_norms();
    assert!(div_d < 2e-24 && div_b < 1e-20, "{div_d}, {div_b}");
    near(wave.energy() / before, 1., 2e-14);
    for i in 0..n {
        let x = (i as f64 + 0.5) * dx;
        near(
            wave.electric()[i][0],
            (TAU * (x - speed * wave.time())).sin(),
            0.011,
        );
    }
}

#[test]
fn dielectric_interface_matches_fresnel_field_amplitudes() {
    // At normal incidence from vacuum into n=2 glass, the electric field
    // amplitude ratios are r=(1-2)/(1+2) and t=1+r.
    let n = 512;
    let dx = 1. / n as f64;
    let dt = 0.8 * dx / C;
    let mut solver = Yee::new([n, 1, 1], dx, dt).unwrap();
    solver
        .set_dielectric(|[x, _, _]| if x < 0.5 { 1. } else { 4. })
        .unwrap();
    let profile = |x: f64| (-((x - 0.25) / 0.035).powi(2)).exp();
    solver
        .set_fields(
            |[x, _, _]| [0., profile(x), 0.],
            |[x, _, _]| [0., 0., profile(x + C * dt / 2.) / C],
        )
        .unwrap();
    let before = solver.energy();
    for _ in 0..n / 2 {
        solver.step().unwrap();
    }
    let incident_side = solver.electric()[..n / 2]
        .iter()
        .map(|e| e[1])
        .fold(0., f64::min);
    let far_side = solver.electric()[n / 2..]
        .iter()
        .map(|e| e[1])
        .fold(0., f64::max);
    near(incident_side, -1. / 3., 0.005);
    near(far_side, 2. / 3., 0.005);
    near(solver.energy() / before, 1., 2e-14);
}

#[test]
fn imposed_current_updates_amperes_law_at_midpoint() {
    let dt = 0.4 / C;
    let mut field = Yee::new([3, 5, 1], 1., dt).unwrap();
    field.set_dielectric(|_| 2.).unwrap();
    field.step_with_current(|_, t| [0., 0., t / dt]).unwrap();
    let exact = -dt / (4. * EPSILON_0);
    for e in field.electric() {
        near(e[2], exact, 1e-13);
    }
    assert!(field.magnetic().iter().all(|b| *b == [0.; 3]));
}

#[test]
fn simultaneous_initialization_half_steps_the_magnetic_field() {
    let mut wave = Yee::new([4, 1, 1], 1., 0.5 / C).unwrap();
    wave.set_simultaneous(|[x, _, _]| [0., x, 0.], |_| [0.; 3])
        .unwrap();
    let b = wave.magnetic().to_vec();
    near(b[1][2], 0.5 * wave.dt(), 1e-22);
    near(b[3][2], -1.5 * wave.dt(), 1e-22);
    wave.step().unwrap();
    for (before, after) in b.iter().zip(wave.magnetic()) {
        near(before[2], -after[2], 1e-22);
    }
}

#[test]
fn guards_reject_bad_inputs_and_failed_updates_are_atomic() {
    for (shape, dx, dt) in [
        ([1, 1, 1], 1., 0.1 / C),
        ([0, 2, 2], 1., 0.1 / C),
        ([usize::MAX, 2, 2], 1., 0.1 / C),
        ([2, 2, 2], 0., 0.1 / C),
        ([2, 2, 2], 1., 0.6 / C),
        ([2, 2, 1], 1., 0.8 / C),
        ([2, 1, 1], 1., 1.1 / C),
        ([1, 1, 2], 1., f64::NAN),
        ([2, 2, 2], 1., 0.),
    ] {
        assert!(Yee::new(shape, dx, dt).is_err());
    }
    let mut wave = Yee::new([10, 10, 1], 1., 0.5 / C).unwrap();
    wave.set_fields(|_| [1.; 3], |_| [0.; 3]).unwrap();
    assert!(
        wave.set_dielectric(|[x, _, _]| if x > 3. { 0. } else { 2. })
            .is_err()
    );
    assert_eq!(wave.dielectric()[0], [1.; 3]);
    assert!(wave.set_fields(|_| [0.; 3], |_| [f64::NAN; 3]).is_err());
    assert!(wave.step_with_current(|_, _| [f64::INFINITY; 3]).is_err());
    assert_eq!(wave.time(), 0.);
    assert_eq!(wave.electric()[0], [1.; 3]);
    wave.step().unwrap();
    assert_eq!(wave.magnetic()[4], [0.; 3]);
    assert!(wave.set_dielectric(|_| 2.).is_err());
}

#[test]
fn uniform_field_energy_matches_continuum_in_joules() {
    use physis_sim::em::MU_0;
    let shape = [5, 3, 7];
    let dx = 0.02;
    let mut wave = Yee::new(shape, dx, 0.5 * dx / C).unwrap();
    wave.set_dielectric(|_| 4.).unwrap();
    wave.set_fields(|_| [3., 4., 0.], |_| [0., 0., 2e-8])
        .unwrap();
    let volume = 105. * dx.powi(3);
    let exact = 0.5 * volume * (4. * EPSILON_0 * 25. + 4e-16 / MU_0);
    near(wave.energy() / exact, 1., 1e-14);
    wave.step().unwrap();
    near(wave.energy() / exact, 1., 1e-14);
}

#[test]
fn highest_frequency_transverse_mode_is_bounded_near_three_dimensional_cfl() {
    let bound = 1. / (C * 3_f64.sqrt());
    assert!(Yee::new([4; 3], 1., bound).is_err());
    let mut field = Yee::new([4; 3], 1., 0.999 * bound).unwrap();
    field
        .set_simultaneous(
            |[x, y, z]| {
                let sign = if (x.floor() + y.floor() + z.floor()) % 2. == 0. {
                    1.
                } else {
                    -1.
                };
                [sign, -sign, 0.]
            },
            |_| [0.; 3],
        )
        .unwrap();
    let energy = field.energy();
    assert!(energy > 0.);
    for _ in 0..500 {
        field.step().unwrap();
        near(field.energy() / energy, 1., 1e-11);
        for e in field.electric() {
            assert!(e[0].abs() <= 1. + 1e-11);
        }
    }
}
