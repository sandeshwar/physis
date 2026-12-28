use super::{Recorder, mechanics::components};
use clap::Args;
use physis_sim::electrostatic::{self, Node};
use physis_sim::em::{C, Yee};
use physis_sim::geometry::Mesh;
use physis_sim::optics::Scene;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub(super) struct Plates {
    /// Nodes per axis of the cubic gap
    #[arg(long,default_value_t=17,value_parser=clap::value_parser!(u32).range(3..=97))]
    grid: u32,
    /// Voltage of the left plate. Right plate is grounded
    #[arg(long, default_value_t = 5., allow_negative_numbers = true)]
    volts: f64,
    /// Plate separation in metres
    #[arg(long, default_value_t = 0.01)]
    gap: f64,
    /// Uniform charge density inside the gap in C/m³
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    charge: f64,
    /// Uniform relative permittivity
    #[arg(long, default_value_t = 1.)]
    permittivity: f64,
}
impl Plates {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let n = self.grid as usize;
        let dx = self.gap / (n - 1) as f64;
        let s = electrostatic::solve(
            [n; 3],
            dx,
            self.permittivity,
            |[i, _, _]| {
                if i == 0 {
                    Node::Electrode(self.volts)
                } else if i == n - 1 {
                    Node::Electrode(0.)
                } else {
                    Node::Charge(self.charge)
                }
            },
            1e-11,
            2000,
        )?;
        if out.enabled() {
            out.row(format_args!("x_m,y_m,z_m,voltage_V,Ex_V_m,Ey_V_m,Ez_V_m"))?;
            for (i, (&v, &[a, b, c])) in s.voltage.iter().zip(&s.electric).enumerate() {
                out.row(format_args!(
                    "{},{},{},{v},{a},{b},{c}",
                    (i % n) as f64 * dx,
                    (i / n % n) as f64 * dx,
                    (i / n / n) as f64 * dx
                ))?;
            }
        }
        let midpoint = (n / 2) * (n * n + n + 1);
        Ok(format!(
            "plates | {n}³ nodes | {} iterations | relative residual {:.3e}\nnear center {:.9} V | electric field {:.9?} V/m",
            s.iterations, s.relative_residual, s.voltage[midpoint], s.electric[midpoint]
        ))
    }
}

#[derive(Debug, Args)]
pub(super) struct Wave {
    /// Samples along a periodic one-metre line
    #[arg(long,default_value_t=128,value_parser=clap::value_parser!(u32).range(16..=8192))]
    grid: u32,
    /// Refractive index of the uniform medium, at least 1
    #[arg(long, default_value_t = 1.)]
    index: f64,
    /// Number of electromagnetic updates
    #[arg(long,default_value_t=100,value_parser=clap::value_parser!(u32).range(1..=100000))]
    steps: u32,
}

impl Wave {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        if self.index < 1. || !self.index.is_finite() {
            return Err("wave index must be finite and at least 1".into());
        }
        let n = self.grid as usize;
        let dx = 1. / f64::from(self.grid);
        let dt = 0.8 * dx / C;
        let speed = C / self.index;
        let mut wave = Yee::new([n, 1, 1], dx, dt)?;
        wave.set_dielectric(|_| self.index * self.index)?;
        // Unit-amplitude Gaussian with periodic separation from its center.
        let pulse = |x: f64| (-0.5 * (((x + 0.3).rem_euclid(1.) - 0.5) / 0.05).powi(2)).exp();
        wave.set_fields(
            |[x, _, _]| [0., pulse(x), 0.],
            |[x, _, _]| [0., 0., pulse(x + speed * dt / 2.) / speed],
        )?;
        let start = wave.energy();
        if !start.is_normal() || start < 0. {
            return Err("initial electromagnetic energy outside numerical range".into());
        }
        out.row(format_args!("step,t_E_s,x_E_m,Ey_V_m,t_B_s,x_B_m,Bz_T"))?;
        for i in 0..=self.steps {
            if i != 0 {
                wave.step()?
            }
            if out.enabled() {
                for (j, (e, b)) in wave.electric().iter().zip(wave.magnetic()).enumerate() {
                    let x = dx * j as f64;
                    out.row(format_args!(
                        "{i},{},{x},{},{},{},{}",
                        wave.time(),
                        e[1],
                        wave.time() - 0.5 * dt,
                        x + 0.5 * dx,
                        b[2]
                    ))?;
                }
            }
        }
        let peak = wave
            .electric()
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a[1].total_cmp(&b[1]))
            .unwrap()
            .0 as f64
            * dx;
        let expected = (0.2 + speed * wave.time()).rem_euclid(1.);
        Ok(format!(
            "wave | {} steps | {:.6e} s\npulse peak {peak:.6} m | expected {expected:.6} m | relative energy change {:.3e}",
            self.steps,
            wave.time(),
            wave.energy() / start - 1.
        ))
    }
}

#[derive(Debug, Args)]
pub(super) struct Optics {
    /// OBJ or STL solid. Without this flag, use a unit sphere centered at zero
    #[arg(long)]
    mesh: Option<PathBuf>,
    /// Treat the mesh as a two-sided perfect mirror, open surfaces allowed
    #[arg(long, requires = "mesh", conflicts_with = "index")]
    mirror: bool,
    /// Refractive index inside the object
    #[arg(long, default_value_t = 1.5)]
    index: f64,
    /// Ambient refractive index
    #[arg(long, default_value_t = 1.)]
    ambient: f64,
    /// Starting point in metres
    #[arg(long,default_value="-2,0.4,0",value_name="X,Y,Z",value_parser=components::<3>)]
    origin: [f64; 3],
    /// Initial direction of propagation
    #[arg(long,default_value="1,0,0",value_name="X,Y,Z",value_parser=components::<3>)]
    direction: [f64; 3],
    /// Limit successive refractions and reflections
    #[arg(long,default_value_t=32,value_parser=clap::value_parser!(u32).range(1..=10000))]
    hits: u32,
}

impl Optics {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let mut scene = Scene::new(self.ambient)?;
        if let Some(path) = &self.mesh {
            let mesh = Mesh::load(path)?;
            if self.mirror {
                scene.add_mirror(mesh)
            } else {
                scene.add_mesh(mesh, self.index)?
            }
        } else {
            scene.add_sphere([0.; 3], 1., self.index)?
        }
        let trace = scene.trace(self.origin, self.direction, self.hits as usize)?;
        out.row(format_args!(
            "hit,x_m,y_m,z_m,out_x,out_y,out_z,reflected,reflectance,reflected_power"
        ))?;
        for (i, b) in trace.hits.iter().enumerate() {
            let [x, y, z] = b.point;
            let [a, c, d] = b.outgoing;
            out.row(format_args!(
                "{i},{x},{y},{z},{a},{c},{d},{},{},{}",
                b.reflected, b.reflectance, b.reflected_power
            ))?;
        }
        Ok(format!(
            "optics | {} hits | {}\nexit direction {:.9?} | power fraction {:.9}",
            trace.hits.len(),
            if trace.escaped {
                "escaped"
            } else {
                "hit limit reached"
            },
            trace.direction,
            trace.power
        ))
    }
}

#[derive(Debug, Args)]
pub(super) struct Weather {
    /// Cells per side of a 1 km vertical slice
    #[arg(long,default_value_t=48,value_parser=clap::value_parser!(u32).range(4..=512))]
    grid: u32,
    /// Simulated seconds
    #[arg(long, default_value_t = 120.)]
    duration: f64,
    /// Equal output intervals
    #[arg(long,default_value_t=60,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
    /// Run with dry air, leaving only heat and smoke
    #[arg(long)]
    dry: bool,
}

impl Weather {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        use physis_sim::weather::Atmosphere;
        let n = self.grid as usize;
        let mut air = Atmosphere::plume(n)?;
        if self.dry {
            let mut cells = air.cells().to_vec();
            for cell in &mut cells {
                cell.vapor = 0.;
                cell.cloud = 0.;
                cell.rain = 0.;
            }
            air = Atmosphere::new(*air.config(), cells)?;
        }
        let water = air.water();
        let dx = air.config().side / n as f64;
        let mut steps = 0;
        let mut highest_cloud = 0_f64;
        let mut highest_rain = 0_f64;
        out.row(format_args!(
            "time_s,x_m,height_m,temperature_K,smoke,vapor_kg_kg,cloud_kg_kg,rain_kg_kg"
        ))?;
        for frame in 0..=self.frames {
            if frame > 0 {
                steps += air.step(self.duration / f64::from(self.frames))?
            }
            for (i, c) in air.cells().iter().enumerate() {
                highest_cloud = highest_cloud.max(c.cloud);
                highest_rain = highest_rain.max(c.rain);
                if out.enabled() {
                    let x = (0.5 + (i % n) as f64) * dx;
                    let z = (0.5 + (i / n) as f64) * dx;
                    out.row(format_args!(
                        "{},{x},{z},{},{},{},{},{}",
                        air.time(),
                        c.temperature,
                        c.smoke,
                        c.vapor,
                        c.cloud,
                        c.rain
                    ))?;
                }
            }
        }
        let smoke = air.cells().iter().map(|c| c.smoke).sum::<f64>();
        let height = air
            .cells()
            .iter()
            .enumerate()
            .map(|(i, c)| c.smoke * (0.5 + (i / n) as f64) * dx)
            .sum::<f64>()
            / smoke;
        Ok(format!(
            "weather | {n}² cells | {steps} wind steps | {:.3} s\nmean smoke height {height:.3} m | sampled peak cloud {highest_cloud:.6e} kg/kg | rain {highest_rain:.6e} kg/kg\nwater on ground {:.6e} kg/m | water balance error {:.3e} kg/m",
            air.time(),
            air.fallout(),
            air.water() + air.fallout() - water
        ))
    }
}
