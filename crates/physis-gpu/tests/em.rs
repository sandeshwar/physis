//! Independent tests of the periodic GPU Maxwell solver. No physis-sim
//! dependency is required to run the GPU crate in isolation.

use physis_gpu::{Device, GpuError, YeeSolver};
use std::f64::consts::TAU;
use std::sync::Mutex;

const C: f64 = 299_792_458.;
type Vector = [f64; 3];

#[test]
fn both_entry_points_validate_without_an_adapter() {
    let source = format!(
        "{}\n{}",
        physis_gpu::float_float::WGSL,
        include_str!("../src/em.wgsl")
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 2);
}

fn with_device(test: impl FnOnce(&Device)) {
    // Serialize readback tests on Metal.
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new() {
        Ok(device) => {
            eprintln!("Yee adapter: {}", device.info());
            test(&device);
        }
        Err(GpuError::NoAdapter(message)) => eprintln!("Skipping GPU Yee test: {message}"),
        Err(err) => panic!("Device request failed: {err}"),
    }
}

fn max_error(actual: &[Vector], expected: &[Vector]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

#[test]
fn periodic_plane_wave_matches_discrete_dispersion_across_batches() {
    with_device(|device| {
        // A plane wave is an exact eigenmode of the discrete scheme at
        // sin(omega dt/2) = c dt/(n dx) sin(k dx/2).
        let cells = 257;
        let index = 1.51;
        let dx = 1. / cells as f64;
        let dt = 0.83 * dx / C;
        let kdx = 7. * TAU / cells as f64;
        let phase = 2. * ((C / index) * dt / dx * (kdx / 2.).sin()).asin();
        let e_at = |step: f64| -> Vec<Vector> {
            (0..cells)
                .map(|i| [0., (kdx * i as f64 - phase * step).sin(), 0.])
                .collect()
        };
        let b_at = |step: f64| -> Vec<Vector> {
            (0..cells)
                .map(|i| {
                    [
                        0.,
                        0.,
                        index / C * (kdx * (i as f64 + 0.5) - phase * (step - 0.5)).sin(),
                    ]
                })
                .collect()
        };
        let dielectric = vec![[index * index; 3]; cells];
        let mut wave = YeeSolver::new(
            device,
            [cells, 1, 1],
            dx,
            dt,
            &e_at(0.),
            &b_at(0.),
            &dielectric,
        )
        .unwrap();
        let before = wave.energy();
        assert!(before > 0.);
        wave.advance(0).unwrap();
        assert_eq!(wave.time(), 0.);
        assert_eq!(wave.electric(), e_at(0.));
        wave.advance(5).unwrap();
        wave.advance(508).unwrap();
        assert_eq!(wave.time(), dt * 513.);
        assert_eq!(wave.divergence_norms(), (0., 0.));
        let de = max_error(wave.electric(), &e_at(513.));
        let db = max_error(wave.magnetic(), &b_at(513.)) * C;
        let drift = wave.energy() / before - 1.;
        eprintln!("plane wave: |ΔE|={de:e}, c|ΔB|={db:e}, relative energy drift={drift:e}");
        assert!(de < 1e-9 && db < 1e-9);
        assert!(drift.abs() < 1e-10);
    });
}

#[test]
fn gaussian_travels_at_c_over_index_in_vacuum_and_glass() {
    with_device(|device| {
        let cells = 512;
        let dx = 1. / cells as f64;
        let dt = 0.8 * dx / C;
        let pulse = |x: f64| (-0.5 * (((x + 0.3).rem_euclid(1.) - 0.5) / 0.05).powi(2)).exp();
        for index in [1., 1.5] {
            let speed = C / index;
            let field = |t: f64, electric: bool| -> Vec<Vector> {
                (0..cells)
                    .map(|i| {
                        let x = i as f64 * dx - speed * t;
                        if electric {
                            [0., pulse(x), 0.]
                        } else {
                            [0., 0., pulse(x + dx * 0.5 + speed * dt * 0.5) / speed]
                        }
                    })
                    .collect()
            };
            let mut wave = YeeSolver::new(
                device,
                [cells, 1, 1],
                dx,
                dt,
                &field(0., true),
                &field(0., false),
                &vec![[index * index; 3]; cells],
            )
            .unwrap();
            let initial = wave.energy();
            wave.advance(100).unwrap();
            // The continuum pulse has a small truncation error at finite dx.
            let de = max_error(wave.electric(), &field(wave.time(), true));
            let db = max_error(wave.magnetic(), &field(wave.time(), false)) * speed;
            let drift = wave.energy() / initial - 1.;
            eprintln!("Gaussian n={index}: |ΔE|={de:e}, v|ΔB|={db:e}, relative drift={drift:e}");
            assert!(de < 0.0005 && db < 0.0005);
            assert!(drift.abs() < 1e-10);
        }
    });
}

fn reference_step(size: [usize; 3], dt_dx: f64, er: &[Vector], e: &mut [Vector], b: &mut [Vector]) {
    let [nx, ny, nz] = size;
    let at = |x: usize, y: usize, z: usize| x % nx + nx * (y % ny + ny * (z % nz));
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = at(x, y, z);
                let [u, v, w] = e[i];
                let right = e[at(x + 1, y, z)];
                let top = e[at(x, y + 1, z)];
                let front = e[at(x, y, z + 1)];
                b[i][0] -= dt_dx * ((top[2] - w) - (front[1] - v));
                b[i][1] -= dt_dx * ((front[0] - u) - (right[2] - w));
                b[i][2] -= dt_dx * ((right[1] - v) - (top[0] - u));
            }
        }
    }
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = at(x, y, z);
                let [u, v, w] = b[i];
                let left = b[at(x + nx - 1, y, z)];
                let bottom = b[at(x, y + ny - 1, z)];
                let back = b[at(x, y, z + nz - 1)];
                e[i][0] += C * C * dt_dx * ((w - bottom[2]) - (v - back[1])) / er[i][0];
                e[i][1] += C * C * dt_dx * ((u - back[0]) - (w - left[2])) / er[i][1];
                e[i][2] += C * C * dt_dx * ((v - left[1]) - (u - bottom[0])) / er[i][2];
            }
        }
    }
}

#[test]
fn multidimensional_curls_with_heterogeneous_edges_match_f64_and_preserve_gauss_laws() {
    with_device(|device| {
        for size in [[1, 19, 1], [17, 1, 13], [7, 11, 5]] {
            let cells = size.into_iter().product::<usize>();
            let dx = 0.012;
            let dt = 0.55 * dx / C;
            let generate = |f: fn(f64) -> f64| -> Vec<Vector> {
                (0..cells)
                    .map(|i| std::array::from_fn(|a| f((3 * i + a) as f64)))
                    .collect()
            };
            let mut e = generate(|x| (x * 0.67).sin());
            let mut b = generate(|x| (x * 0.11).cos() / C);
            let er = generate(|x| 1. + x % 7. / 4.);
            let mut wave = YeeSolver::new(device, size, dx, dt, &e, &b, &er).unwrap();
            let before = wave.energy();
            let (d0, b0) = wave.divergence_norms();
            assert!(d0 > 0. && b0 > 0.);
            for _ in 0..23 {
                reference_step(size, dt / dx, &er, &mut e, &mut b);
            }
            wave.advance(23).unwrap();
            let (d1, b1) = wave.divergence_norms();
            let de = max_error(wave.electric(), &e);
            let db = max_error(wave.magnetic(), &b) * C;
            eprintln!("size {size:?} vs CPU: |ΔE|={de:e}, c|ΔB|={db:e}");
            assert!(de < 1e-10 && db < 1e-10);
            assert!((d1 / d0 - 1.).abs() < 1e-10);
            assert!((b1 / b0 - 1.).abs() < 1e-10);
            assert!((wave.energy() / before - 1.).abs() < 1e-10);
        }
    });
}

#[test]
fn non_finite_result_keeps_last_valid_snapshot() {
    with_device(|device| {
        let b = 0.9 * f64::MAX / C;
        let magnetic = [[0., 0., b], [0., 0., -b]];
        let electric = [[0.; 3]; 2];
        // The first E update would exceed f64::MAX after conversion to SI.
        let mut wave = YeeSolver::new(
            device,
            [2, 1, 1],
            1.,
            0.8 / C,
            &electric,
            &magnetic,
            &[[1.; 3]; 2],
        )
        .unwrap();
        assert!(matches!(wave.advance(1), Err(GpuError::Readback(_))));
        assert_eq!(wave.time(), 0.);
        assert_eq!(wave.electric(), electric);
        assert_eq!(wave.magnetic(), magnetic);
        assert!(wave.advance(1).is_err());
    });
}

#[test]
fn invalid_geometry_materials_and_fields_fail_before_dispatch() {
    with_device(|device| {
        let good = [[1.; 3]; 8];
        let dt = 0.5 / C;
        let grid = [2; 3];
        for (shape, spacing, step) in [
            ([1; 3], 1., dt),
            ([0, 2, 4], 1., dt),
            ([usize::MAX, 2, 1], 1., dt),
            (grid, 0., dt),
            (grid, f64::NAN, dt),
            (grid, 1., 0.),
            (grid, 1., 0.58 / C),
            ([4, 2, 1], 1., 0.71 / C),
            ([8, 1, 1], 1., 1.01 / C),
            (grid, 1., f64::NAN),
        ] {
            assert!(YeeSolver::new(device, shape, spacing, step, &good, &good, &good).is_err());
        }
        for bad in [0., f64::NAN, f64::INFINITY, 1e78] {
            let mut er = good;
            er[4][1] = bad;
            assert!(YeeSolver::new(device, grid, 1., dt, &good, &good, &er).is_err());
        }
        let invalid = [[f64::NAN; 3]; 8];
        for (e, b, er) in [
            (&good[1..], &good[..], &good[..]),
            (&good, &good[1..], &good),
            (&good, &good, &good[1..]),
            (&invalid, &good, &good),
            (&good, &invalid, &good),
        ] {
            assert!(YeeSolver::new(device, grid, 1., dt, e, b, er).is_err());
        }
    });
}
