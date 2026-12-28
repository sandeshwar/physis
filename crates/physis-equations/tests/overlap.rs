use physis_equations::{
    Program, compile,
    coupling::{Evolution, HeatExchange},
};

const BOX: &str = "0..1, 0..1";
const LINK: HeatExchange = HeatExchange {
    left_capacity: 200.,
    right_capacity: 400.,
    conductance: 200.,
};

fn model(bounds: &str, n: usize, source: &str) -> Program {
    let dim = bounds.split(',').count();
    let text = format!(
        "domain D : Volume{dim}D<m> [box: ({bounds})]
       field temp : Scalar<K> @Cell over D = 300<K>
       law Heat() over D {{ d/dt(temp) == {source} }}
       solve Test for 2<s> {{ max_dt: 0.1<s> }}"
    );
    compile(&physis_syntax::parse(&text).unwrap(), Some(n)).unwrap()
}
fn field(p: &Program, t: f64) -> Evolution<'_> {
    Evolution::from_values(p, 0., vec![vec![t; p.grid().shape.iter().product()]]).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-10 + 2e-12 * b.abs(), "{a} vs {b}");
}

#[test]
fn nonmatching_3d_grids_exchange_uniform_heat_at_the_exact_rate() {
    let a = model("0..1, 0..2, 0..3", 3, "0<K/s>");
    let b = model("0..1, 0..2, 0..3", 5, "0<K/s>");
    let plan = LINK.overlap(&a, &b).unwrap();
    assert_eq!(plan.intersections(), 7usize.pow(3));
    close(plan.volume(), 6.);
    let mut x = field(&a, 400.);
    let mut y = field(&b, 250.);
    let mut total = 0.;
    for end in [0.125, 0.25, 0.5, 1., 2.] {
        total += plan
            .advance_to(&mut x, "temp", &mut y, "temp", end)
            .unwrap();
        let gap = 150. * (-1.5 * end).exp();
        for &t in &x.solution().values[0] {
            close(t, 300. + gap * 2. / 3.);
        }
        for &t in &y.solution().values[0] {
            close(t, 300. - gap / 3.);
        }
        close(total, 6. * LINK.left_capacity * (100. - gap * 2. / 3.));
    }
}

#[test]
fn partial_cell_uses_whole_capacity_and_only_intersected_conductance() {
    let a = model("0..2, 0..2", 2, "0<K/s>");
    let b = model("1.5..2.5, 1.5..3.5", 1, "0<K/s>");
    let plan = LINK.overlap(&a, &b).unwrap();
    assert_eq!(plan.intersections(), 1);
    close(plan.volume(), 0.25);
    let mut x = field(&a, 400.);
    let mut y = field(&b, 300.);
    let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
    let gap = 100. * (-0.25_f64 * (1. + 0.25)).exp();
    assert_eq!(&x.solution().values[0][..3], &[400.; 3]);
    close(x.solution().values[0][3], 320. + 0.8 * gap);
    close(y.solution().values[0][0], 320. - 0.2 * gap);
    close(q, 800. * (20. - 0.2 * gap));
}

#[test]
fn a_hot_and_a_cold_patch_exchange_heat_through_one_coarse_cell() {
    let a = model(BOX, 1, "0<K/s>");
    let b = model(BOX, 2, "0<K/s>");
    let mut x = field(&a, 300.);
    let mut y = Evolution::from_values(&b, 0., vec![vec![400., 250., 250., 300.]]).unwrap();
    let plan = LINK.overlap(&a, &b).unwrap();
    let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
    close(q, 0.);
    close(x.solution().values[0][0], 300.);
    for (t, initial) in y.solution().values[0].iter().zip([400., 250., 250., 300.]) {
        close(*t, 300. + (initial - 300.) * (-0.5_f64).exp());
    }
}

#[test]
fn unequal_offset_nonuniform_layers_conserve_energy_without_overshoot() {
    let a = model("0..2, 0..2", 5, "0<K/s>");
    let b = model("0.5..1.5, 0.1..3.1", 3, "0<K/s>");
    let mut x =
        Evolution::from_values(&a, 0., vec![(0..25).map(|i| 275. + i as f64).collect()]).unwrap();
    let mut y = field(&b, 350.);
    let plan = HeatExchange {
        conductance: 50000.,
        ..LINK
    }
    .overlap(&a, &b)
    .unwrap();
    let heat = |e: &Evolution<'_>, c: f64| {
        e.solution().values[0].iter().sum::<f64>()
            * e.program().grid().spacing.iter().product::<f64>()
            * c
    };
    let lx = heat(&x, 200.);
    let ry = heat(&y, 400.);
    close(plan.volume(), 1.9);
    let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
    close(lx - heat(&x, 200.), q);
    close(heat(&y, 400.) - ry, q);
    assert!(q < 0.);
    for t in x.solution().values[0].iter().chain(&y.solution().values[0]) {
        assert!((275. - 1e-12..=350. + 1e-12).contains(t));
    }
    close(x.solution().values[0][0], 275.);
    close(y.solution().values[0][8], 350.);
}

#[test]
fn stiff_and_zero_links_agree_with_limiting_states() {
    let a = model(BOX, 3, "0<K/s>");
    let b = model(BOX, 5, "0<K/s>");
    for g in [0., 1e12] {
        let mut x = field(&a, 400.);
        let mut y = field(&b, 250.);
        let plan = HeatExchange {
            conductance: g,
            ..LINK
        }
        .overlap(&a, &b)
        .unwrap();
        let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
        close(q, if g == 0. { 0. } else { 20_000. });
        for &v in &x.solution().values[0] {
            close(v, if g == 0. { 400. } else { 300. });
        }
        for &v in &y.solution().values[0] {
            close(v, if g == 0. { 250. } else { 300. });
        }
    }
}

#[test]
fn invalid_or_stale_plans_and_failed_steps_leave_both_states_unmodified() {
    let a = model(BOX, 2, "2<K/s>");
    let b = model("1..2, 0..1", 2, "0<K/s>");
    let c = model("0..1, 0..1, 0..1", 2, "0<K/s>");
    let d = model(BOX, 3, "1<K> / (t - 0.1<s>)");
    assert!(LINK.overlap(&a, &b).is_err());
    assert!(LINK.overlap(&a, &c).is_err());
    assert!(
        HeatExchange {
            conductance: f64::NAN,
            ..LINK
        }
        .overlap(&a, &d)
        .is_err()
    );
    let mut x = field(&a, 400.);
    let mut y = field(&d, 250.);
    let plan = LINK.overlap(&a, &d).unwrap();
    assert!(
        plan.advance_to(&mut y, "temp", &mut x, "temp", 0.5)
            .is_err()
    );
    assert!(
        plan.advance_to(&mut x, "temp", &mut y, "temp", 0.5)
            .is_err()
    );
    assert_eq!(x.solution().time, 0.);
    assert_eq!(y.solution().time, 0.);
    assert_eq!(x.solution().values[0], [400.; 4]);
    assert_eq!(y.solution().values[0], [250.; 9]);
    x.advance_to(0.5).unwrap();
    assert!(
        plan.advance_to(&mut x, "temp", &mut y, "temp", 0.6)
            .is_err()
    );
}

#[test]
fn aligned_plan_keeps_exact_fast_path() {
    let a = model(BOX, 3, "2<K/s>");
    let b = model(BOX, 3, "0<K/s>");
    let plan = LINK.overlap(&a, &b).unwrap();
    let mut x = field(&a, 400.);
    let mut y = field(&b, 250.);
    let mut x_ref = field(&a, 400.);
    let mut y_ref = field(&b, 250.);
    let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
    let q_ref = LINK
        .advance_to(&mut x_ref, "temp", &mut y_ref, "temp", 1.)
        .unwrap();
    assert_eq!(q, q_ref);
    assert_eq!(x.solution().values, x_ref.solution().values);
    assert_eq!(y.solution().values, y_ref.solution().values);
}

#[test]
fn narrow_strip_with_high_conductance_preserves_finite_transfer() {
    let a = model(BOX, 1, "0<K/s>");
    let b = model("0.999999..1.999999, 0..1", 1, "0<K/s>");
    let mut x = field(&a, 400.);
    let mut y = field(&b, 250.);
    let plan = HeatExchange {
        conductance: 2e8,
        ..LINK
    }
    .overlap(&a, &b)
    .unwrap();
    let gap = 150. * (-1.5e6 * plan.volume()).exp();
    let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
    close(x.solution().values[0][0], 300. + gap * 2. / 3.);
    close(y.solution().values[0][0], 300. - gap / 3.);
    close(q, 200. * (100. - gap * 2. / 3.));
}
