//! Language and CLI front end to the co-rotational truss solver.
use super::{Recorder, mechanics::components};
use clap::Args;
use physis_sim::truss::{Bar, Fatigue, Node, Plasticity, Softening, Truss};

#[derive(Debug, Args)]
pub(super) struct Options {
    /// Position (m), three fixed-direction flags (0/1) and attached payload (kg)
    #[arg(long,required=true,value_name="X,Y,Z,FIX_X,FIX_Y,FIX_Z,MASS",value_parser=components::<7>)]
    node: Vec<[f64; 7]>,
    /// Connect two node indices (zero-based) with cross-section area in m²
    #[arg(long,required=true,value_name="A,B,AREA",value_parser=components::<3>)]
    bar: Vec<[f64; 3]>,
    /// Young's modulus in Pa
    #[arg(long, default_value_t = 200e9)]
    young: f64,
    /// Bar mass density in kg/m³
    #[arg(long, default_value_t = 7850.)]
    density: f64,
    /// Yield stress and isotropic hardening modulus in Pa
    #[arg(long,value_name="YIELD,HARDENING",value_parser=components::<2>)]
    plastic: Option<[f64; 2]>,
    /// Plastic strain at damage onset and further extension to failure in metres
    #[arg(long,requires="plastic",value_name="STRAIN,OPENING",value_parser=components::<2>)]
    softening: Option<[f64; 2]>,
    /// Alternating stress (Pa), cycles at this stress and S–N exponent
    #[arg(long,value_name="AMPLITUDE,CYCLES,EXPONENT",value_parser=components::<3>)]
    fatigue: Option<[f64; 3]>,
    /// Squared sine force pulse at a node with a peak vector (N), start and end times (s)
    #[arg(long,value_name="NODE,FX,FY,FZ,START,END",value_parser=components::<6>)]
    pulse: Vec<[f64; 6]>,
    /// Downward acceleration (m/s²)
    #[arg(long, default_value_t = 9.80665)]
    gravity: f64,
    #[arg(long, default_value_t = 0.5)]
    duration: f64,
    /// Upper limit on step size (s), also bounded by the elastic stability limit
    #[arg(long, default_value_t = 0.0001)]
    max_dt: f64,
    #[arg(long,default_value_t=100,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
}

impl Options {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        if !(self.gravity.is_finite()
            && self.gravity >= 0.
            && self.duration.is_finite()
            && self.duration > 0.
            && self.max_dt.is_finite()
            && self.max_dt > 0.)
        {
            return Err("invalid gravity, duration or max_dt".into());
        }
        let valid = |i: f64| i >= 0. && i.fract() == 0. && i < self.node.len() as f64;
        let mut nodes = Vec::with_capacity(self.node.len());
        for &[x, y, z, a, b, c, payload] in &self.node {
            if [a, b, c].iter().any(|f| *f != 0. && *f != 1.) {
                return Err("node constraints must be 0 or 1".into());
            }
            nodes.push(Node {
                position: [x, y, z],
                velocity: [0.; 3],
                fixed: [a, b, c].map(|v| v == 1.),
                payload,
            });
        }
        let plasticity = self.plastic.map(|[yield_stress, hardening]| Plasticity {
            yield_stress,
            hardening,
            fracture: self.softening.map(|[onset_strain, opening]| Softening {
                onset_strain,
                opening,
            }),
        });
        let fatigue =
            self.fatigue.map(
                |[reference_amplitude, reference_cycles, exponent]| Fatigue {
                    reference_amplitude,
                    reference_cycles,
                    exponent,
                },
            );
        let mut bars = Vec::with_capacity(self.bar.len());
        for &[i, j, area] in &self.bar {
            if !valid(i) || !valid(j) {
                return Err("bar refers to an invalid node".into());
            }
            bars.push(Bar {
                ends: [i as usize, j as usize],
                area,
                young: self.young,
                density: self.density,
                plasticity,
                fatigue,
            });
        }
        let mut model = Truss::new(nodes, bars)?;
        let mut limit = self.max_dt.min(model.dt_limit());
        for &[i, _, _, _, a, b] in &self.pulse {
            if !valid(i) || a < 0. || b <= a {
                return Err("pulse needs a node and 0 <= start < end".into());
            }
            // Ensure a short transient cannot silently disappear between steps.
            limit = limit.min((b - a) / 32.);
        }
        let period = self.duration / self.frames as f64;
        let count = (period / limit).ceil().max(1.);
        if count * self.frames as f64 > 10_000_000. || !(period / count).is_normal() {
            return Err("truss time scale exceeds the 10 million step limit".into());
        }
        let h = period / count;
        let count = count as usize;
        let gravity: Vec<_> = model
            .masses()
            .iter()
            .map(|m| [0., 0., -m * self.gravity])
            .collect();
        let mut forces = gravity.clone();
        let mut first = None;
        let mut broken = 0;
        out.row(format_args!("time_s,bar,node_a,node_b,ax_m,ay_m,az_m,bx_m,by_m,bz_m,strain,stress_Pa,plastic_strain,damage,fatigue_damage,broken"))?;
        let steps = self.frames as usize * count;
        for k in 0..=steps {
            let mut failures = 0;
            if k > 0 {
                forces.copy_from_slice(&gravity);
                let time = (k as f64 - 0.5) * h;
                for &[id, fx, fy, fz, a, b] in &self.pulse {
                    if time > a && time < b {
                        let scale = (std::f64::consts::PI * ((time - a) / (b - a)))
                            .sin()
                            .powi(2);
                        for (v, x) in forces[id as usize].iter_mut().zip([fx, fy, fz]) {
                            *v += scale * x;
                        }
                    }
                }
                failures = model.step(h, &forces)?;
                if failures > 0 {
                    first.get_or_insert(k as f64 * h);
                }
                broken += failures;
            }
            if out.enabled() && (k % count == 0 || failures > 0) {
                for (index, ([a, b, _], state)) in self.bar.iter().zip(model.states()).enumerate() {
                    let [x, y, z] = model.nodes()[*a as usize].position;
                    let [u, v, w] = model.nodes()[*b as usize].position;
                    out.row(format_args!(
                        "{},{index},{a},{b},{x},{y},{z},{u},{v},{w},{},{},{},{},{},{}",
                        k as f64 * h,
                        state.strain,
                        state.stress,
                        state.plastic_strain,
                        state.damage,
                        state.fatigue_damage,
                        u8::from(state.broken())
                    ))?;
                }
            }
        }
        let event = first.map_or_else(String::new, |t| format!(" | first break {t:.9} s"));
        Ok(format!(
            "truss | {} nodes | {} bars | {steps} steps | {broken} broken{event}",
            self.node.len(),
            self.bar.len()
        ))
    }
}
