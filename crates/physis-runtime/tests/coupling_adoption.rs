//! Adoption proof for the general coupling graph: the
//! `GridExchangeParticipant` adapters in
//! `physis_runtime::coupling` reproduce the legacy
//! overlapping-grid heat exchange of
//! `physis_equations::coupling` (the `HeatExchange::overlap`
//! plan in `crates/physis-equations/src/coupling/overlap.rs`)
//! when driven through `run_exchange`.
//!
//! Path taken: the legacy public API is accessible from this
//! package test crate (`physis-runtime` depends on
//! `physis-equations`, whose `coupling` module and
//! `OverlapExchange` are public), so the reference numbers
//! below come from the real legacy plan, not a transcribed
//! copy. A transcribed reference would only have proved the
//! adapter matches a transcription.
//!
//! Scenario, copied from `docs/grid-exchange.md` and the
//! overlap tests that back it: unit square, 12x12 left grid
//! and 19x19 right grid, left/right capacities 1000/2000,
//! conductance 1000, duration 1 s in 20 frames (exchange
//! interval 0.05 s), starting means 320 K and 290 K. The
//! layer diffusivities 0.01 and 0.002 m^2/s are those of
//! `examples/equations/hot_layer.phys` / `cold_layer.phys`.
//!
//! Dimension translation, stated honestly: the legacy
//! programs are 2D and the runtime adapter is 1D (cell
//! edges), and the legacy intra-program diffusion is an
//! RK-integrated periodic discretization while the adapter
//! diffusion is one explicit finite-volume step. The test
//! therefore isolates the exchange operator with spatially
//! uniform initial fields (the documented starting means):
//! diffusion flux is then identically zero in both paths,
//! exchange preserves uniformity under the full coverage of
//! this scenario, and every cell value is directly
//! comparable. The documented final means (about 304.463 K
//! and 297.769 K, weighted mean 300 K) are the analytic
//! uniform-field values and are asserted as well.

use physis_equations::{
    Program, compile,
    coupling::{Evolution, HeatExchange},
};
use physis_runtime::coupling::{
    CouplingError, ExchangeReport, GridExchangeConfig, GridExchangeParticipant, Participant,
    run_exchange,
};
use physis_syntax::parse;

const LEFT_GRID: usize = 12;
const RIGHT_GRID: usize = 19;
const LEFT_CAPACITY: f64 = 1000.0;
const RIGHT_CAPACITY: f64 = 2000.0;
const CONDUCTANCE: f64 = 1000.0;
const FRAMES: usize = 20;
const DURATION: f64 = 1.0;
const LEFT_TEMP: f64 = 320.0;
const RIGHT_TEMP: f64 = 290.0;
const LEFT_DIFFUSIVITY: f64 = 0.01;
const RIGHT_DIFFUSIVITY: f64 = 0.002;

fn uniform_edges(n: usize) -> Vec<f64> {
    (0..=n).map(|i| i as f64 / n as f64).collect()
}

fn make_pair() -> (GridExchangeParticipant, GridExchangeParticipant) {
    let left_edges = uniform_edges(LEFT_GRID);
    let right_edges = uniform_edges(RIGHT_GRID);
    let left = GridExchangeParticipant::new(
        "left",
        "left.temps",
        "right.temps",
        GridExchangeConfig {
            edges: left_edges.clone(),
            partner_edges: right_edges.clone(),
            temps: vec![LEFT_TEMP; LEFT_GRID],
            partner_temps: vec![RIGHT_TEMP; RIGHT_GRID],
            diffusivity: LEFT_DIFFUSIVITY,
            partner_diffusivity: RIGHT_DIFFUSIVITY,
            own_capacity: LEFT_CAPACITY,
            partner_capacity: RIGHT_CAPACITY,
            conductance: CONDUCTANCE,
        },
    )
    .expect("left adapter must construct");
    let right = GridExchangeParticipant::new(
        "right",
        "right.temps",
        "left.temps",
        GridExchangeConfig {
            edges: right_edges,
            partner_edges: left_edges,
            temps: vec![RIGHT_TEMP; RIGHT_GRID],
            partner_temps: vec![LEFT_TEMP; LEFT_GRID],
            diffusivity: RIGHT_DIFFUSIVITY,
            partner_diffusivity: LEFT_DIFFUSIVITY,
            own_capacity: RIGHT_CAPACITY,
            partner_capacity: LEFT_CAPACITY,
            conductance: CONDUCTANCE,
        },
    )
    .expect("right adapter must construct");
    (left, right)
}

fn exchange_dt() -> f64 {
    DURATION / FRAMES as f64
}

fn exchange_fields() -> Vec<String> {
    vec!["left.temps".to_string(), "right.temps".to_string()]
}

fn run_adapter_rounds(rounds: usize) -> (Vec<f64>, Vec<f64>, ExchangeReport) {
    let (mut left, mut right) = make_pair();
    let report = {
        let mut participants: [&mut dyn Participant; 2] = [&mut left, &mut right];
        run_exchange(&mut participants, exchange_dt(), rounds, &exchange_fields())
            .expect("adapter exchange run must succeed")
    };
    (left.temps().to_vec(), right.temps().to_vec(), report)
}

fn integral(temps: &[f64], edges: &[f64]) -> f64 {
    temps
        .iter()
        .zip(edges.windows(2))
        .map(|(temp, width)| temp * (width[1] - width[0]))
        .sum()
}

fn adapter_pair() -> (GridExchangeParticipant, GridExchangeParticipant) {
    make_pair()
}

fn adapter_energy(left: &GridExchangeParticipant, right: &GridExchangeParticipant) -> f64 {
    left.own_capacity() * integral(left.temps(), left.edges())
        + right.own_capacity() * integral(right.temps(), right.edges())
}

fn legacy_model(n: usize) -> Program {
    let text = "domain Sheet : Volume2D<m> [box: (0..1, 0..1)]\n\
         field temp : Scalar<K> @Cell over Sheet = 300<K>\n\
         law Heat() over Sheet { d/dt(temp) == 0<K/s> }\n\
         solve Test for 1<s> { max_dt: 0.1<s> }";
    compile(&parse(text).unwrap(), Some(n)).unwrap()
}

fn legacy_energy(values: &[f64], n: usize, capacity: f64) -> f64 {
    capacity * values.iter().sum::<f64>() / (n * n) as f64
}

fn max_pairwise_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .flat_map(|x| b.iter().map(move |y| (x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[test]
fn graph_exchange_reproduces_legacy_overlap_exchange() {
    // Legacy reference through the public overlap plan.
    let left_program = legacy_model(LEFT_GRID);
    let right_program = legacy_model(RIGHT_GRID);
    let link = HeatExchange {
        left_capacity: LEFT_CAPACITY,
        right_capacity: RIGHT_CAPACITY,
        conductance: CONDUCTANCE,
    };
    let plan = link
        .overlap(&left_program, &right_program)
        .expect("legacy overlap plan must build");
    assert!(
        (plan.volume() - 1.0).abs() < 1e-12,
        "volume {}",
        plan.volume()
    );
    assert!(plan.intersections() > 0);
    let mut legacy_left = Evolution::from_values(
        &left_program,
        0.0,
        vec![vec![LEFT_TEMP; LEFT_GRID * LEFT_GRID]],
    )
    .unwrap();
    let mut legacy_right = Evolution::from_values(
        &right_program,
        0.0,
        vec![vec![RIGHT_TEMP; RIGHT_GRID * RIGHT_GRID]],
    )
    .unwrap();
    let legacy_energy_before =
        legacy_energy(&legacy_left.solution().values[0], LEFT_GRID, LEFT_CAPACITY)
            + legacy_energy(
                &legacy_right.solution().values[0],
                RIGHT_GRID,
                RIGHT_CAPACITY,
            );
    let mut transfer = 0.0;
    for frame in 1..=FRAMES {
        let end = frame as f64 / FRAMES as f64;
        transfer += plan
            .advance_to(&mut legacy_left, "temp", &mut legacy_right, "temp", end)
            .expect("legacy exchange interval must succeed");
    }
    let legacy_left_temps = legacy_left.solution().values[0].clone();
    let legacy_right_temps = legacy_right.solution().values[0].clone();
    let legacy_energy_after = legacy_energy(&legacy_left_temps, LEFT_GRID, LEFT_CAPACITY)
        + legacy_energy(&legacy_right_temps, RIGHT_GRID, RIGHT_CAPACITY);

    // Uniformity of the legacy fields justifies the direct
    // cell-value comparison with the 1D adapter fields.
    assert!(max_pairwise_diff(&[legacy_left_temps[0]], &legacy_left_temps) < 1e-9);
    assert!(max_pairwise_diff(&[legacy_right_temps[0]], &legacy_right_temps) < 1e-9);

    // Graph path through run_exchange with the adapters.
    let (mut left, mut right) = adapter_pair();
    // One substep per round by construction: 0.05 s is below
    // both explicit diffusion limits.
    assert!(exchange_dt() <= left.stable_dt());
    assert!(exchange_dt() <= right.stable_dt());
    let energy_before = adapter_energy(&left, &right);
    let report = {
        let mut participants: [&mut dyn Participant; 2] = [&mut left, &mut right];
        run_exchange(&mut participants, exchange_dt(), FRAMES, &exchange_fields())
            .expect("adapter exchange run must succeed")
    };
    assert_eq!(report.exchanges, FRAMES);
    assert_eq!(report.substeps_per_participant, vec![FRAMES, FRAMES]);
    assert!((report.time - DURATION).abs() < 1e-12);
    let energy_after = adapter_energy(&left, &right);

    let left_diff = max_pairwise_diff(left.temps(), &legacy_left_temps);
    let right_diff = max_pairwise_diff(right.temps(), &legacy_right_temps);
    println!(
        "legacy-vs-adapter max diff: left {left_diff:.3e}, right {right_diff:.3e}; adapter energy drift {:.3e} (abs), {:.3e} (rel)",
        (energy_after - energy_before).abs(),
        (energy_after - energy_before).abs() / energy_before.abs(),
    );
    assert!(left_diff < 1e-9, "left temps differ by {left_diff}");
    assert!(right_diff < 1e-9, "right temps differ by {right_diff}");

    // Analytic uniform-field finals from docs/grid-exchange.md:
    // equilibrium 300 K, gap 30 K decaying at
    // G * (1/Cl + 1/Cr) = 1.5 /s for 1 s.
    let gap = (LEFT_TEMP - RIGHT_TEMP) * (-1.5_f64 * DURATION).exp();
    let equilibrium = (LEFT_CAPACITY * LEFT_TEMP + RIGHT_CAPACITY * RIGHT_TEMP)
        / (LEFT_CAPACITY + RIGHT_CAPACITY);
    let expected_left = equilibrium + gap * RIGHT_CAPACITY / (LEFT_CAPACITY + RIGHT_CAPACITY);
    let expected_right = equilibrium - gap * LEFT_CAPACITY / (LEFT_CAPACITY + RIGHT_CAPACITY);
    for value in left.temps() {
        assert!(
            (value - expected_left).abs() < 1e-8,
            "left {value} vs analytic {expected_left}"
        );
    }
    for value in right.temps() {
        assert!(
            (value - expected_right).abs() < 1e-8,
            "right {value} vs analytic {expected_right}"
        );
    }

    // Energy: the exchange books the same heat on both sides,
    // so the capacity-weighted total is conserved to roundoff
    // (asserted relative; the printed line gives the absolute
    // drift on the 900000 J/m scale of this scenario).
    let drift = (energy_after - energy_before).abs();
    assert!(
        drift / energy_before.abs() < 1e-12,
        "adapter energy drift {drift} from {energy_before}"
    );
    // Absolute drift on the 900000 J/m scale (one ulp there is
    // about 1.2e-10, so the relative bound above is the
    // meaningful <1e-10 statement).
    assert!(drift < 1e-9, "adapter absolute energy drift {drift}");
    assert!(
        (legacy_energy_after - legacy_energy_before).abs() / legacy_energy_before.abs() < 1e-12,
        "legacy energy drift {}",
        (legacy_energy_after - legacy_energy_before).abs()
    );
    // Net transfer agrees with the legacy booked transfer.
    let adapter_left_loss = LEFT_CAPACITY * (LEFT_TEMP - left.temps()[0]);
    assert!(
        (adapter_left_loss - transfer).abs() < 1e-5,
        "adapter transfer {adapter_left_loss} vs legacy {transfer}"
    );
}

/// Participant wrapper that advances its inner adapter and
/// then fails on a chosen step, simulating a participant that
/// fails after mutating its own state mid-round.
struct FailingAfterSteps {
    inner: GridExchangeParticipant,
    fail_on_step: usize,
    steps: usize,
}

impl Participant for FailingAfterSteps {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn stable_dt(&self) -> f64 {
        self.inner.stable_dt()
    }

    fn step(
        &mut self,
        dt: f64,
        exchange: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, CouplingError> {
        self.steps += 1;
        let result = self.inner.step(dt, exchange);
        if self.steps == self.fail_on_step {
            return Err(CouplingError::ParticipantFailed {
                participant: self.inner.id().to_string(),
                message: "injected failure after advancing".to_string(),
            });
        }
        result
    }

    fn checkpoint_fields(&self) -> Vec<(String, Vec<f64>)> {
        self.inner.checkpoint_fields()
    }

    fn restore_fields(&mut self, fields: &[(String, Vec<f64>)]) -> Result<(), CouplingError> {
        self.inner.restore_fields(fields)
    }
}

#[test]
fn failing_adapter_rolls_back_failed_round_to_pre_exchange_temps() {
    // Reference: three committed rounds.
    let (ref_left, ref_right, _) = run_adapter_rounds(3);
    // Reference: the fourth round really would have moved
    // both sides, so equality after rollback is not vacuous.
    let (four_left, four_right, _) = run_adapter_rounds(4);
    assert_ne!(four_left, ref_left);
    assert_ne!(four_right, ref_right);

    // Failing run: rounds 1-3 commit, the first substep of
    // round 4 advances the right adapter and then fails. The
    // left adapter has already completed round 4 by then.
    let (mut left, right_inner) = make_pair();
    let mut right = FailingAfterSteps {
        inner: right_inner,
        fail_on_step: 4,
        steps: 0,
    };
    let result = {
        let mut participants: [&mut dyn Participant; 2] = [&mut left, &mut right];
        run_exchange(&mut participants, exchange_dt(), FRAMES, &exchange_fields())
    };
    match result {
        Err(CouplingError::ParticipantFailed {
            participant,
            message,
        }) => {
            assert_eq!(participant, "right");
            assert!(message.contains("injected failure"), "{message}");
        }
        other => panic!("expected ParticipantFailed, got {other:?}"),
    }
    // Both adapters are back at their pre-round (after round
    // 3) temps, exactly.
    assert_eq!(left.temps(), ref_left.as_slice());
    assert_eq!(right.inner.temps(), ref_right.as_slice());
}

/// Heat moves between the two sides and is never lost, however many substeps
/// a round takes and whichever side needs them.
#[test]
fn grid_exchange_conserves_heat_over_substeps() {
    // A: two 0.5 m cells, capacity 1000, 300 K. B: one 1 m cell, 2000, 290 K.
    let halves = vec![0.0, 0.5, 1.0];
    let whole = vec![0.0, 1.0];
    for (diffusivity, rounds, dt) in [
        (0.0, 100, 0.1),
        (0.125, 100, 0.1),
        (5.0, 100, 0.1),
        (5.0, 10, 1.0),
        (50.0, 2, 1.0),
    ] {
        let side = |id: &str, partner: &str, a_side: bool| {
            let pick = |a: &Vec<f64>, b: &Vec<f64>| if a_side { a.clone() } else { b.clone() };
            let (hot, cold) = (vec![300.0; 2], vec![290.0]);
            let pair = |a: f64, b: f64| if a_side { (a, b) } else { (b, a) };
            let (own_d, partner_d) = pair(diffusivity, 0.0);
            let (own_c, partner_c) = pair(1000.0, 2000.0);
            GridExchangeParticipant::new(
                id,
                &format!("{id}.temp"),
                &format!("{partner}.temp"),
                GridExchangeConfig {
                    edges: pick(&halves, &whole),
                    partner_edges: pick(&whole, &halves),
                    temps: pick(&hot, &cold),
                    partner_temps: pick(&cold, &hot),
                    diffusivity: own_d,
                    partner_diffusivity: partner_d,
                    own_capacity: own_c,
                    partner_capacity: partner_c,
                    conductance: 1000.0,
                },
            )
            .unwrap()
        };
        let mut a = side("a", "b", true);
        let mut b = side("b", "a", false);
        let fields = ["a.temp".to_string(), "b.temp".to_string()];
        run_exchange(&mut [&mut a, &mut b], dt, rounds, &fields).unwrap();
        let (warm, cool) = (0.5 * (a.temps()[0] + a.temps()[1]), b.temps()[0]);
        let heat = 1000.0 * warm + 2000.0 * cool;
        assert!(
            (heat / 880_000.0 - 1.0).abs() < 1e-12,
            "D {diffusivity}: {heat}"
        );
        // The difference decays at G (1/C_a + 1/C_b) = 1.5 per second.
        let expected = 10.0 * (-1.5 * dt * rounds as f64).exp();
        assert!(
            (warm - cool - expected).abs() < 1e-6,
            "D {diffusivity}: {warm} {cool}"
        );
    }
}
