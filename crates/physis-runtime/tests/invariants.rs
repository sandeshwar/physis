//! Invariant: a uniform temperature stays uniform under a prescribed velocity,
//! including with a solid body in the domain. Nothing heats or cools, so any
//! spread is heat made up by the transport scheme. Lowering may refuse a
//! setup it cannot transport correctly, but must not run it wrongly.
use physis_runtime::lower::{Config, lower_with_grid};
use physis_runtime::simulate::{FinalField, execute};
use physis_syntax::parse;

/// Splitmix64, so that the sweep is varied and repeatable.
struct Random(u64);

impl Random {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        low + (high - low) * (z >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Density, specific heat and conductivity.
type Material = [f64; 3];

const FLUID: Material = [998.0, 4184.0, 0.6];

struct Case {
    velocity: [f64; 2],
    body: Material,
    centre: [f64; 2],
    radius: f64,
    temperature: f64,
}

impl Case {
    /// Every third body is made of the fluid's own material, every third
    /// differs from it in one property only.
    fn draw(random: &mut Random, index: usize) -> Self {
        let mut body = FLUID;
        match index % 3 {
            0 => {}
            1 => {
                let property = random.between(0.0, 3.0) as usize;
                body[property] *= random.between(1.5, 8.0);
            }
            _ => {
                body = [
                    random.between(500.0, 8000.0),
                    random.between(300.0, 2000.0),
                    random.between(0.1, 200.0),
                ];
            }
        }
        let mut speed = || random.between(-0.02, 0.02);
        let velocity = [speed(), speed()];
        Self {
            velocity,
            body,
            centre: [random.between(0.3, 0.7), random.between(0.3, 0.7)],
            radius: random.between(0.06, 0.2),
            temperature: random.between(250.0, 700.0),
        }
    }

    fn source(&self) -> String {
        let Self {
            velocity: [vx, vy],
            body: [rho, cp, k],
            centre: [x, y],
            radius,
            temperature,
        } = *self;
        let [fluid_rho, fluid_cp, fluid_k] = FLUID;
        format!(
            r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 5mm..5cm]
material Water {{
    rho0: {fluid_rho}<kg/m³>, mu: 1.0e-3<Pa*s>, cp: {fluid_cp}<J/(kg*K)>,
    k: {fluid_k}<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>
}}
material Solid {{ rho: {rho}<kg/m³>, cp: {cp}<J/(kg*K)>, k: {k}<W/(m*K)> }}
field v : Vector<m/s> @Edge over Tank = ({vx}, {vy})<m/s>
field T : Scalar<K> @Cell over Tank = {temperature}<K>
body Disk : RigidBody<Solid> {{
    shape: Circle2D(radius: {radius}<m>), pos: ({x}, {y})<m>,
    vel: (0, 0)<m/s>, omega: 0<rad/s>,
    field T_s : Scalar<K> @Cell over self = {temperature}<K>
}}
law FluidThermal(m: Water) over Tank \ Disk conserves energy {{
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
}}
law SolidThermal(m: Solid) over Disk conserves energy {{
    m.rho * m.cp * (DT_s/Dt) == ∇ · (m.k * ∇T_s)
}}
couple FluidSolid on S = ∂(Tank ∩ Disk) {{
    T|_S == Disk.T_s|_S
    (-Water.k * ∇T · n_out)|_S == (-Solid.k * ∇Disk.T_s · n_out)|_S
}}
solve Drift for 100<s> {{
    timestep : local_cfl(max_courant: 0.5)
}}
"#
        )
    }
}

#[test]
fn a_uniform_temperature_stays_uniform_under_a_prescribed_velocity() {
    let mut random = Random(4);
    let (mut ran, mut refused) = (0, 0);
    for index in 0..24 {
        let case = Case::draw(&mut random, index);
        let source = case.source();
        let items = parse(&source).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
        let config = match lower_with_grid(&items, Some(32)) {
            Ok(config) => config,
            Err(error) => {
                // Only the material jump is a reason to refuse.
                let message = error.to_string();
                assert!(
                    case.body != FLUID && message.contains("uniform velocity"),
                    "{message}\n{source}"
                );
                refused += 1;
                continue;
            }
        };
        assert!(matches!(config, Config::Thermal(_)), "{source}");
        let outcome = execute(&config, Some(20)).unwrap_or_else(|e| panic!("{e}\n{source}"));
        let Some(FinalField::TwoD { field, .. }) = outcome.field else {
            panic!("no temperature field\n{source}");
        };
        let worst = field
            .cells()
            .map(|(i, j)| (field.value(i as isize, j as isize) - case.temperature).abs())
            .fold(0.0, f64::max);
        assert!(
            worst <= 1e-9 * case.temperature,
            "temperature moved by {worst} K after {} steps\n{source}",
            outcome.steps
        );
        ran += 1;
    }
    assert!(ran >= 8 && refused >= 8, "ran {ran}, refused {refused}");
}
