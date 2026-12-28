use physis_sim::frame::{Beam, Frame, Node};
use std::f64::consts::PI;

const E: f64 = 200e9;
const I: f64 = 1.6e-5;
const L: f64 = 4.;
fn column(n: usize) -> (Vec<Node>, Vec<Beam>) {
    let nodes = (0..=n)
        .map(|i| Node {
            position: [L * i as f64 / n as f64, 0., 0.],
            fixed: [i == 0; 6],
        })
        .collect();
    let beams = (0..n)
        .map(|i| Beam {
            ends: [i, i + 1],
            area: 0.01,
            iy: 2. * I,
            iz: I,
            torsion: 2.5 * I,
            young: E,
            shear: 80e9,
            local_y: [0., 1., 0.],
        })
        .collect();
    (nodes, beams)
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9 * b.abs().max(1e-4), "{a} expected {b}");
}

#[test]
fn cantilever_under_all_six_load_components() {
    let (nodes, beams) = column(1);
    let b = beams[0];
    let frame = Frame::new(&nodes, &beams).unwrap();
    let load = [200., -500., 800., 40., -10., 50.];
    let result = frame.analyze(&[[0.; 6], load], 1e6).unwrap();
    assert!(result.buckling.is_none());
    let [a, y, z, t, p, q] = load;
    let [u, v, w, rx, ry, rz] = result.displacement[1];
    close(u, a * L / (E * b.area));
    close(v, (y * L.powi(3) / 3. + q * L * L / 2.) / (E * b.iz));
    close(w, (z * L.powi(3) / 3. - p * L * L / 2.) / (E * b.iy));
    close(rx, t * L / (b.shear * b.torsion));
    close(ry, (-z * L * L / 2. + p * L) / (E * b.iy));
    close(rz, (y * L * L / 2. + q * L) / (E * b.iz));
    for (i, expected) in [-a, -y, -z, -t, z * L - p, -y * L - q]
        .into_iter()
        .enumerate()
    {
        close(result.reactions[0][i], expected);
        close(result.end_forces[0][0][i], expected);
        close(result.end_forces[0][1][i], load[i]);
    }
    assert_eq!(result.reactions[1], [0.; 6]);
}

#[test]
fn rotated_beam_recovers_global_reactions_and_local_shear() {
    let (mut nodes, mut beams) = column(1);
    nodes[1].position = [0.6 * L, 0., 0.8 * L];
    beams[0].local_y = [-0.8, 0., 0.6];
    let frame = Frame::new(&nodes, &beams).unwrap();
    let result = frame
        .analyze(&[[0.; 6], [-800., 0., 600., 0., 0., 0.]], 1e6)
        .unwrap();
    let v = 1000. * L.powi(3) / (3. * E * I);
    close(result.displacement[1][0], -0.8 * v);
    close(result.displacement[1][2], 0.6 * v);
    close(result.end_forces[0][1][1], 1000.);
    close(result.reactions[0][4], 4000.);
    assert!(result.buckling.is_none());
}

#[test]
fn first_mode_and_critical_load_converge_for_multiple_end_conditions() {
    for (left_fixed, right_fixed, effective) in
        [(true, false, 2.), (false, true, 1.), (true, true, 0.5)]
    {
        let exact = PI.powi(2) * E * I / (effective * L).powi(2);
        let mut previous = f64::INFINITY;
        for n in [2, 4, 8, 16] {
            let (mut nodes, beams) = column(n);
            if !left_fixed {
                nodes[0].fixed = [true, true, true, true, false, false];
            }
            if right_fixed {
                nodes[n].fixed = [false, true, true, false, left_fixed, left_fixed];
            }
            let frame = Frame::new(&nodes, &beams).unwrap();
            let mut loads = vec![[0.; 6]; n + 1];
            loads[n][0] = -1e6;
            let buckling = frame.analyze(&loads, 1e5).unwrap().buckling.unwrap();
            let error = (buckling.factor * 1e6 / exact - 1.).abs();
            eprintln!("effective length {effective}L, {n} beams, relative error {error:.4e}");
            assert!(error < previous);
            previous = error;
            let mode = &buckling.mode;
            for v in mode {
                for j in [0, 2, 3, 4] {
                    assert!(v[j].abs() < 1e-8);
                }
            }
            if !left_fixed && n == 16 {
                for (i, v) in mode.iter().enumerate() {
                    assert!(
                        (v[1] / mode[n / 2][1] - (PI * i as f64 / n as f64).sin()).abs() < 1e-6
                    );
                }
            }
        }
        assert!(previous < 4e-5, "{previous}");
    }
}

#[test]
fn repeated_solve_obeys_search_range_and_load_scaling() {
    let (nodes, beams) = column(8);
    let frame = Frame::new(&nodes, &beams).unwrap();
    let mut loads = vec![[0.; 6]; 9];
    loads[8][0] = -1e6;
    assert!(frame.analyze(&loads, 0.1).unwrap().buckling.is_none());
    let factor = frame.analyze(&loads, 1.).unwrap().buckling.unwrap().factor;
    assert!(factor < 1.);
    loads[8][0] *= 0.5;
    let second = frame.analyze(&loads, 10.).unwrap().buckling.unwrap().factor;
    close(factor * 2., second);
    loads[8][0] *= -1.;
    assert!(frame.analyze(&loads, 1e6).unwrap().buckling.is_none());
}

#[test]
fn supported_midpoint_load_and_reversed_connectivity() {
    let (mut nodes, mut beams) = column(2);
    nodes[0].fixed = [true, true, true, true, false, false];
    nodes[2].fixed = [false, true, true, false, false, false];
    beams[1].ends.reverse();
    let mut loads = [[0.; 6]; 3];
    loads[1][1] = -1000.;
    loads[0][1] = -123.;
    let response = Frame::new(&nodes, &beams)
        .unwrap()
        .analyze(&loads, 1.)
        .unwrap();
    close(
        response.displacement[1][1],
        -1000. * L.powi(3) / (48. * E * I),
    );
    close(response.reactions[0][1], 623.);
    close(response.reactions[2][1], 500.);
    close(response.end_forces[0][1][5].abs(), 1000. * L / 4.);
}

#[test]
fn rejects_mechanisms_bad_sections_invalid_axes_and_overflow() {
    let (mut nodes, beams) = column(1);
    let mut b = beams[0];
    let frame = Frame::new(&nodes, &[b]).unwrap();
    assert!(frame.analyze(&[], 1.).is_err());
    assert!(frame.analyze(&[[0.; 6]; 2], 0.).is_err());
    assert!(frame.analyze(&[[0.; 6]; 2], f64::NAN).is_err());
    assert!(frame.analyze(&[[0.; 6], [f64::INFINITY; 6]], 1.).is_err());
    assert!(frame.analyze(&[[0.; 6], [f64::MAX; 6]], 1.).is_err());
    for iy in [0., -1., f64::NAN, f64::MAX] {
        assert!(Frame::new(&nodes, &[Beam { iy, ..b }]).is_err());
    }
    b.local_y = [1., 1e-12, 0.];
    assert!(Frame::new(&nodes, &[b]).is_err());
    b.ends = [0, 2];
    assert!(Frame::new(&nodes, &[b]).is_err());
    nodes[0].fixed = [false; 6];
    assert!(Frame::new(&nodes, &beams).is_err());
    nodes[0].fixed = [true, true, true, false, false, false];
    assert!(Frame::new(&nodes, &beams).is_err());
    nodes[0] = nodes[1];
    assert!(Frame::new(&nodes, &beams).is_err());
}

#[test]
fn tangent_response_tracks_beam_column_solution_under_tension_and_compression() {
    let (nodes, beams) = column(16);
    let frame = Frame::new(&nodes, &beams).unwrap();
    let mut loads = [[0.; 6]; 17];
    let lateral = 1000.;
    loads[16][1] = lateral;
    // Solution to EI y'' = F (L-x) + P (y(L) - y(x)) for a fixed-free beam.
    for compression in [-200000., 200000., 400000.] {
        loads[16][0] = -compression;
        let k_l = L * (f64::abs(compression) / (E * I)).sqrt();
        let shape = if compression > 0. {
            k_l.tan()
        } else {
            k_l.tanh()
        };
        let expected = lateral * L / compression * (shape / k_l - 1.);
        let result = frame.analyze(&loads, 100.).unwrap();
        let y = result.tangent_displacement.unwrap()[16][1];
        assert!((y / expected - 1.).abs() < 1e-6, "{y}, expected {expected}");
    }
    loads[16][0] = -500000.;
    assert!(
        frame
            .analyze(&loads, 1.)
            .unwrap()
            .tangent_displacement
            .is_none()
    );
}

#[test]
fn rotated_planar_mechanisms_fail_before_solving() {
    for n in [1, 4, 16, 64] {
        let (mut nodes, mut beams) = column(n);
        // The diagonal pin/roller column can rotate freely about its local axis.
        for node in &mut nodes {
            let x = node.position[0];
            node.position = [x * 0.6, x * 0.8, 0.];
        }
        for beam in &mut beams {
            beam.local_y = [0., 0., 1.];
        }
        nodes[0].fixed = [true, true, true, false, false, false];
        nodes[n].fixed = [false, true, true, false, false, false];
        assert!(
            Frame::new(&nodes, &beams).is_err(),
            "free twist of {n} beams"
        );
    }
}
