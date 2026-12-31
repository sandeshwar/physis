//! The pressure force on a body must not depend on the constant that the
//! closed-tank pressure is only defined up to, also when the body rests on a
//! wall or in a corner and has no fluid on that side.

use physis_discir::flow::{FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{FlowConfig3D, IncompressibleFlow3D};
use physis_discir::*;

const N: usize = 16;

fn assert_close(a: f64, b: f64, scale: f64, what: &str) {
    assert!((a - b).abs() < 1e-12 * scale, "{what}: {a:e} against {b:e}");
}

#[test]
fn the_pressure_force_does_not_depend_on_the_gauge() {
    let grid = Grid2D::square(1., N).unwrap();
    let mut flow = IncompressibleFlow::new(grid.clone(), FlowConfig::new(0.01)).unwrap();
    flow.set_body_pivot([0.4, 0.3]);
    for centre in [[0.5, 0.5], [0.5, 0.15], [0.15, 0.85], [0.85, 0.5]] {
        let body = Region::disk(&grid, centre, 0.17);
        let response = |gauge: f64| {
            let mut potential = vec![0.; N * N];
            for (i, j) in grid.iter_cells().filter(|&(i, j)| !body.contains(i, j)) {
                potential[j * N + i] = gauge + (0.3 * i as f64).sin() + 0.1 * j as f64;
            }
            flow.body_pressure_response_from_potential(&potential, &body, 0.1)
                .unwrap()
        };
        let (force, moment) = response(0.);
        let (shifted, shifted_moment) = response(1e3);
        for axis in 0..2 {
            assert_close(shifted[axis], force[axis], 1e3, "force");
        }
        assert_close(shifted_moment, moment, 1e3, "moment");
        assert!(force[1].abs() > 1e-4, "the fixture must press on the body");
    }
}

#[test]
fn the_pressure_force_does_not_depend_on_the_gauge_3d() {
    let grid = Grid3D::cube(1., N).unwrap();
    let mut flow = IncompressibleFlow3D::new(grid.clone(), FlowConfig3D::new(0.01)).unwrap();
    flow.set_body_pivot([0.4, 0.3, 0.6]);
    for centre in [
        [0.5; 3],
        [0.5, 0.15, 0.5],
        [0.15, 0.85, 0.85],
        [0.85, 0.5, 0.15],
    ] {
        let body = Region3D::sphere(&grid, centre, 0.17);
        let response = |gauge: f64| {
            let mut potential = vec![0.; N * N * N];
            for (index, value) in potential.iter_mut().enumerate() {
                let (i, j, k) = (index % N, index / N % N, index / N / N);
                if !body.contains(i, j, k) {
                    *value =
                        gauge + (0.3 * i as f64).sin() + 0.1 * j as f64 - 0.05 * (k * k) as f64;
                }
            }
            flow.body_pressure_response_from_potential(&potential, &body, 0.1)
                .unwrap()
        };
        let (force, torque) = response(0.);
        let (shifted, shifted_torque) = response(1e3);
        for axis in 0..3 {
            assert_close(shifted[axis], force[axis], 1e3, "force");
            assert_close(shifted_torque[axis], torque[axis], 1e3, "torque");
        }
        assert!(force[1].abs() > 1e-5, "the fixture must press on the body");
    }
}
