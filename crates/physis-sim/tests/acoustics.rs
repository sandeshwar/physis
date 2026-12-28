use physis_sim::acoustics::{Wall, Wave};
use std::f64::consts::PI;

#[test]
fn sound_converges_at_second_order_in_a_rigid_duct() {
    fn error(n: usize) -> f64 {
        let dx = 1. / n as f64;
        let exact = |i: usize| (PI * dx * (i as f64 + 0.5)).cos();
        let mut w = Wave::new(
            [n, 1, 1],
            dx,
            343.,
            0.5 * dx / 343.,
            Wall::Rigid,
            |[i, _, _]| Some(exact(i)),
        )
        .unwrap();
        let start = w.energy();
        w.advance(n as u32).unwrap();
        assert!((w.time() - 0.5 / 343.).abs() < 1e-14);
        assert!((w.energy() / start - 1.).abs() < 1e-10);
        w.values().iter().map(|x| x.abs()).fold(0., f64::max)
    }
    assert!((3.9..4.1).contains(&(error(32) / error(64))));
}

#[test]
fn barriers_isolate_chambers_and_slits_transmit_waves() {
    for wall in [Wall::Zero, Wall::Rigid] {
        for slit in [false, true] {
            let mut w = Wave::new([32, 24, 4], 1., 1., 0.5, wall, |[i, j, k]| {
                if i == 16 && !(slit && (9..15).contains(&j)) {
                    return None;
                }
                Some(if i == 7 && j == 12 && k == 1 { 1. } else { 0. })
            })
            .unwrap();
            let start = w.energy();
            w.advance(40).unwrap();
            assert!((w.energy() / start - 1.).abs() < 1e-12);
            let transmitted = w
                .values()
                .chunks(32)
                .flat_map(|row| &row[17..])
                .map(|x| x * x)
                .sum::<f64>();
            assert_eq!(transmitted > 1e-6, slit);
        }
    }
}

#[test]
fn pressure_rejects_unstable_or_invalid_grids() {
    for size in [[0, 3, 1], [usize::MAX, 32, 1], [16, 16, 16]] {
        assert!(Wave::new(size, 1., 1., 0.6, Wall::Rigid, |_| Some(0.)).is_err());
    }
    assert!(Wave::new([8, 1, 1], 1., 1., 0.5, Wall::Rigid, |_| None).is_err());
    assert!(Wave::new([8, 1, 1], 1., 1., 0.5, Wall::Rigid, |_| Some(f64::NAN)).is_err());
}
