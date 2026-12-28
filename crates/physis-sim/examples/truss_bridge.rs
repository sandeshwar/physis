//! A 40 m planar Warren truss with pin and roller supports. Compare two
//! peak loads or halve the step using the second optional argument.
//! cargo run --release -p physis-sim --example truss_bridge -- 800000 1 > bridge.csv
use physis_sim::truss::{Bar, Fatigue, Node, Plasticity, Softening, Truss};

const PANELS: usize = 16;
const MID: usize = PANELS / 2;

fn bridge() -> Result<Truss, String> {
    let mut nodes = vec![];
    let mut bars = vec![];
    let mut connect = |a, b| {
        bars.push(Bar {
            ends: [a, b],
            area: 0.006,
            young: 200e9,
            density: 7850.,
            plasticity: Some(Plasticity {
                yield_stress: 250e6,
                hardening: 2e9,
                fracture: Some(Softening {
                    onset_strain: 0.0015,
                    opening: 0.0125,
                }),
            }),
            fatigue: Some(Fatigue {
                reference_amplitude: 100e6,
                reference_cycles: 500_000.,
                exponent: 3.,
            }),
        })
    };
    for i in 0..=PANELS {
        nodes.push(Node {
            position: [2.5 * i as f64, 0., 0.],
            velocity: [0.; 3],
            fixed: [i == 0, true, i == 0 || i == PANELS],
            payload: 500.,
        });
    }
    for i in 0..PANELS {
        let top = nodes.len();
        nodes.push(Node {
            position: [2.5 * i as f64 + 1.25, 0., 3.],
            velocity: [0.; 3],
            fixed: [false, true, false],
            payload: 0.,
        });
        connect(i, i + 1);
        connect(i, top);
        connect(i + 1, top);
        if i > 0 {
            connect(top - 1, top);
        }
    }
    Truss::new(nodes, bars)
}

fn pulse(peak: f64, t: f64, dt: f64) -> f64 {
    let phase = ((t - 0.5 * dt - 0.2) / 0.15).clamp(0., 1.);
    peak * (std::f64::consts::PI * phase).sin().powi(2)
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let peak: f64 = args
        .next()
        .unwrap_or_else(|| "800000".into())
        .parse()
        .map_err(|_| "expected peak load in N")?;
    let refinement: usize = args
        .next()
        .unwrap_or_else(|| "1".into())
        .parse()
        .map_err(|_| "expected integer refinement")?;
    if !peak.is_finite() || peak < 0. || !(1..=64).contains(&refinement) || args.next().is_some() {
        return Err("usage: truss_bridge [nonnegative_peak_N] [refinement_1_to_64]".into());
    }
    let mut model = bridge()?;
    let mut loads: Vec<_> = model.masses().iter().map(|m| [0., 0., -9.81 * m]).collect();
    let weight = loads[MID][2];
    let dt = 0.0001 / refinement as f64;
    let mut broken = 0;
    let mut first = None;
    let mut peak_deflection = 0_f64;
    println!("time_s,midspan_z_m,load_N,peak_accumulated_plastic_strain,max_damage,broken");
    for step in 1..=6000 * refinement {
        let t = step as f64 * dt;
        let load = pulse(peak, t, dt);
        loads[MID][2] = weight - load;
        let failures = model.step(dt, &loads)?;
        if failures > 0 && first.is_none() {
            first = Some(t);
        }
        broken += failures;
        let z = model.nodes()[MID].position[2];
        peak_deflection = peak_deflection.max(-z);
        if step % (20 * refinement) == 0 || failures > 0 {
            let strain = model
                .states()
                .iter()
                .map(|s| s.accumulated_plastic_strain)
                .fold(0., f64::max);
            let damage = model.states().iter().map(|s| s.damage).fold(0., f64::max);
            println!("{t:.9},{z:.9},{load:.5},{strain:.9},{damage:.9},{broken}");
        }
    }
    eprintln!(
        "dt {dt:.8} s, peak deflection {peak_deflection:.6} m, first failure {first:?} s, {broken} of {} broken",
        model.states().len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failure_is_load_dependent_and_converges() {
        for (peak, refinement) in [(100000., 1), (800000., 1), (800000., 2)] {
            let (mut model, dt) = (bridge().unwrap(), 0.0001 / refinement as f64);
            let mut forces: Vec<_> = model.masses().iter().map(|m| [0., 0., -9.81 * m]).collect();
            let weight = forces[MID][2];
            let mut first = None;
            for step in 1..=4000 * refinement {
                let t = step as f64 * dt;
                forces[MID][2] = weight - pulse(peak, t, dt);
                if model.step(dt, &forces).unwrap() > 0 {
                    first.get_or_insert(t);
                }
            }
            if peak == 100000. {
                assert!(first.is_none());
                assert!(
                    model
                        .states()
                        .iter()
                        .all(|s| s.accumulated_plastic_strain == 0.)
                );
            } else {
                assert!((first.unwrap() - 0.295625).abs() < dt);
                assert_eq!(model.states().iter().filter(|s| s.broken()).count(), 2);
            }
        }
    }
}
