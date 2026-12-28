use physis_equations::{
    Integrator, Program, compile,
    coupling::{Evolution, HeatExchange},
    run,
};

fn model(source: &str, n: usize) -> Program {
    let text = format!(
        "domain D : Volume2D<m> [box: (0..2, 0..1)]
        field temp : Scalar<K> @Cell over D = 300<K>
        law Heat() over D {{ d/dt(temp) == {source} }}
        solve Test for 2<s> {{ max_dt: 0.01<s> }}"
    );
    compile(&physis_syntax::parse(&text).unwrap(), Some(n)).unwrap()
}

fn link() -> HeatExchange {
    HeatExchange {
        left_capacity: 200.,
        right_capacity: 400.,
        conductance: 200.,
    }
}

#[test]
fn loaded_state_preserves_absolute_forcing_clock_and_integrals() {
    let p = model("2<K/s²> * t", 3);
    let mut state = Evolution::from_values(&p, 0.5, vec![vec![300.; 9]]).unwrap();
    assert!((state.solution().initial_integrals[0] - 600.).abs() < 1e-10);
    state.advance_to(1.).unwrap();
    state.advance_to(2.).unwrap();
    assert!((state.solution().values[0][0] - 303.75).abs() < 1e-10);
    assert_eq!(state.solution().time, 2.);
    assert!(state.advance_to(3.).is_err());
    assert!(state.advance_to(2.).is_err());
    assert!(Evolution::from_values(&p, -1., vec![vec![300.; 9]]).is_err());
    assert!(Evolution::from_values(&p, 0., vec![vec![300.; 8]]).is_err());
    assert!(Evolution::from_values(&p, 0., vec![vec![f64::NAN; 9]]).is_err());
}

#[test]
fn each_cell_exchanges_exactly_its_own_heat_and_preserves_weighted_total() {
    let p = model("0<K/s>", 2);
    let initial = vec![400., 320., 300., 280.];
    let mut a = Evolution::from_values(&p, 0., vec![initial.clone()]).unwrap();
    let mut b = Evolution::new(&p).unwrap();
    let mut transfer = 0.;
    for end in [0.25, 0.5, 1.] {
        transfer += link()
            .advance_to(&mut a, "temp", &mut b, "temp", end)
            .unwrap();
    }
    let mut expected = 0.;
    for (i, t) in initial.into_iter().enumerate() {
        let x = a.solution().values[0][i];
        let y = b.solution().values[0][i];
        assert!((x - y - (t - 300.) * (-1.5_f64).exp()).abs() < 1e-10);
        assert!((x + 2. * y - t - 600.).abs() < 1e-10);
        expected += 0.5 * 200. * (t - x);
    }
    assert!((expected - transfer).abs() < 1e-8);
}

#[test]
fn symmetry_of_exchange_and_exact_local_forcing_give_second_order_splitting() {
    let p = model("2<K/s>", 3);
    let q = model("0<K/s>", 3);
    let exchange = HeatExchange {
        right_capacity: 200.,
        ..link()
    };
    let error = |steps: usize| {
        let mut a = Evolution::new(&p).unwrap();
        let mut b = Evolution::new(&q).unwrap();
        for i in 1..=steps {
            exchange
                .advance_to(&mut a, "temp", &mut b, "temp", i as f64 / steps as f64)
                .unwrap();
        }
        let x = a.solution().values[0][0];
        let y = b.solution().values[0][0];
        assert!((x + y - 602.).abs() < 1e-9);
        (x - y - (1. - (-2_f64).exp())).abs()
    };
    assert!((3.9..4.1).contains(&(error(4) / error(8))));
}

#[test]
fn imex_keeps_its_selected_method_between_exchange_intervals() {
    let p = model("div(0.2<m²/s> * grad(temp))", 20).with_integrator(Integrator::Auto);
    let mut a = Evolution::from_values(
        &p,
        0.,
        vec![
            (0..400)
                .map(|i| if i < 200 { 400. } else { 300. })
                .collect(),
        ],
    )
    .unwrap();
    let mut b = Evolution::new(&p).unwrap();
    for end in [0.01, 0.02, 0.03] {
        link()
            .advance_to(&mut a, "temp", &mut b, "temp", end)
            .unwrap();
        assert_eq!(a.solution().integrator, Integrator::Imex);
        let total = a.solution().values[0].iter().sum::<f64>()
            + 2. * b.solution().values[0].iter().sum::<f64>();
        assert!((total - 950. * 400.).abs() < 1e-7);
    }
}

#[test]
fn failed_evolution_rolls_back_both_programs_and_scratch_buffers_can_be_reused() {
    let p = model("2<K/s>", 3);
    let q = model("1<K> / (t - 0.01<s>)", 3);
    let mut a = Evolution::new(&p).unwrap();
    let mut b = Evolution::new(&q).unwrap();
    assert!(
        link()
            .advance_to(&mut a, "temp", &mut b, "temp", 0.5)
            .is_err()
    );
    assert_eq!(a.solution().time, 0.);
    assert_eq!(b.solution().time, 0.);
    a.advance_to(2.).unwrap();
    let reference = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(a.solution().values, reference.values);
}

#[test]
fn reject_misaligned_grids_missing_fields_bad_units_and_desynchronized_clocks() {
    let p = model("0<K/s>", 3);
    let q = model("0<K/s>", 4);
    let foreign = compile(
        &physis_syntax::parse(
            "domain D : Volume2D<m> [box: (0..2, 0..1)]
        field temp : Scalar<m> @Cell over D = 1<m>
        law Move() over D { d/dt(temp) == 0<m/s> }
        solve Test for 2<s> { max_dt: 0.1<s> }",
        )
        .unwrap(),
        Some(3),
    )
    .unwrap();
    let mut a = Evolution::new(&p).unwrap();
    for program in [&q, &foreign] {
        let mut b = Evolution::new(program).unwrap();
        assert!(
            link()
                .advance_to(&mut a, "temp", &mut b, "temp", 0.1)
                .is_err()
        );
    }
    let mut b = Evolution::new(&p).unwrap();
    assert!(
        link()
            .advance_to(&mut a, "bad", &mut b, "temp", 0.1)
            .is_err()
    );
    let bad = HeatExchange {
        conductance: -1.,
        ..link()
    };
    assert!(bad.advance_to(&mut a, "temp", &mut b, "temp", 0.1).is_err());
    a.advance_to(0.1).unwrap();
    assert!(
        link()
            .advance_to(&mut a, "temp", &mut b, "temp", 0.2)
            .is_err()
    );
}
