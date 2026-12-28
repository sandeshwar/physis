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
    pub(super) fn run(
        &self,
        out: &mut Recorder,
        device: Option<&physis_gpu::Device>,
    ) -> Result<String, String> {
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
        let mut gpu = device
            .map(|d| {
                physis_gpu::YeeSolver::new(
                    d,
                    wave.size(),
                    dx,
                    dt,
                    wave.electric(),
                    wave.magnetic(),
                    wave.dielectric(),
                )
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let start = wave.energy();
        if !start.is_normal() || start < 0. {
            return Err("initial electromagnetic energy outside numerical range".into());
        }
        out.row(format_args!("step,t_E_s,x_E_m,Ey_V_m,t_B_s,x_B_m,Bz_T"))?;
        let stride = if out.enabled() { 1 } else { self.steps };
        for i in (0..=self.steps).step_by(stride as usize) {
            if i != 0 {
                if let Some(solver) = &mut gpu {
                    solver.advance(stride).map_err(|e| e.to_string())?;
                } else {
                    for _ in 0..stride {
                        wave.step()?;
                    }
                }
            }
            if out.enabled() {
                let (time, electric, magnetic) = match &gpu {
                    Some(solver) => (solver.time(), solver.electric(), solver.magnetic()),
                    None => (wave.time(), wave.electric(), wave.magnetic()),
                };
                for (j, (e, b)) in electric.iter().zip(magnetic).enumerate() {
                    let x = dx * j as f64;
                    out.row(format_args!(
                        "{i},{time},{x},{},{},{},{}",
                        e[1],
                        time - 0.5 * dt,
                        x + 0.5 * dx,
                        b[2]
                    ))?;
                }
            }
        }
        let (time, electric, energy) = match &gpu {
            Some(solver) => (solver.time(), solver.electric(), solver.energy()),
            None => (wave.time(), wave.electric(), wave.energy()),
        };
        let peak = electric
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a[1].total_cmp(&b[1]))
            .unwrap()
            .0 as f64
            * dx;
        let expected = (0.2 + speed * time).rem_euclid(1.);
        Ok(format!(
            "wave | {} steps | {time:.6e} s\npulse peak {peak:.6} m | expected {expected:.6} m | relative energy change {:.3e}",
            self.steps,
            energy / start - 1.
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
    /// Simulate a 3D volume instead of a vertical slice
    #[arg(long)]
    volume: bool,
    /// Cells per km along each axis (slice 4–512, default 48, volume 4–64, default 16)
    #[arg(long,value_parser=clap::value_parser!(u32).range(4..=512))]
    grid: Option<u32>,
    /// Initial wind along x in m/s
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    wind: f64,
    /// Evaporation time of rain in dry air in seconds (0 disables evaporation)
    #[arg(long, default_value_t = 0.)]
    rain_evaporation: f64,
    /// CSV profile of height_m,temperature_K,humidity_fraction. Replaces the smoke plume
    #[arg(long, conflicts_with_all = ["temperature","humidity","lapse_rate","dry"])]
    profile: Option<PathBuf>,
    /// Ambient vapour mixing ratio as a fraction of saturation (0–1)
    #[arg(long, default_value_t = 0.90)]
    humidity: f64,
    /// Background temperature decrease in K/m (−0.01 to 0.015)
    #[arg(long, default_value_t = 0.007, allow_negative_numbers = true)]
    lapse_rate: f64,
    /// Sensible heat flux in W/m² at the ground, positive upward
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    surface_heat: f64,
    /// Incident vertical sunlight in W/m²
    #[arg(long, default_value_t = 0.)]
    sunlight: f64,
    /// Enable infrared exchange with a sky at this effective temperature in K
    #[arg(long)]
    sky_temperature: Option<f64>,
    /// Fraction of sunlight reflected at the ground
    #[arg(long, default_value_t = 0.2)]
    albedo: f64,
    /// Latent heat flux from ground evaporation in W/m² (nonnegative)
    #[arg(long, default_value_t = 0.)]
    surface_latent: f64,
    /// Background eddy viscosity and diffusivity in m²/s
    #[arg(long, default_value_t = 2.)]
    mixing: f64,
    /// Vertical scalar mixing length in m for shear and unstable layers (0 disables)
    #[arg(long, default_value_t = 0.)]
    mixing_length: f64,
    /// Allow raindrops to collect cloud water and vary fall speed with concentration
    #[arg(long)]
    warm_rain: bool,
    /// Enable cloud ice, snow and melting
    #[arg(long)]
    ice: bool,
    /// Background temperature at ground level, kelvin
    #[arg(long, default_value_t = 295.)]
    temperature: f64,
    /// Snow settling speed in m/s
    #[arg(long, default_value_t = 1.)]
    snow_speed: f64,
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
        use physis_sim::weather::{Atmosphere, Atmosphere3D, AtmosphereConfig};
        let n = self.grid.unwrap_or(if self.volume { 16 } else { 48 }) as usize;
        let mut cfg = AtmosphereConfig::new(n);
        cfg.wind = self.wind;
        cfg.rain_evaporation = self.rain_evaporation;
        cfg.humidity = self.humidity;
        cfg.lapse_rate = self.lapse_rate;
        cfg.surface_heat = self.surface_heat;
        cfg.sunlight = self.sunlight;
        cfg.sky_temperature = self.sky_temperature;
        cfg.albedo = self.albedo;
        cfg.surface_latent = self.surface_latent;
        cfg.mixing = self.mixing;
        cfg.mixing_length = self.mixing_length;
        cfg.warm_rain = self.warm_rain;
        cfg.ice = self.ice;
        cfg.temperature = self.temperature;
        cfg.snow_speed = self.snow_speed;
        if let Some(path) = &self.profile {
            let src =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let context = |e: String| format!("{}: {e}", path.display());
            if self.volume {
                self.record(
                    Atmosphere3D::from_profile_csv(cfg, &src).map_err(context)?,
                    out,
                )
            } else {
                self.record(
                    Atmosphere::from_profile_csv(cfg, &src).map_err(context)?,
                    out,
                )
            }
        } else if self.volume {
            self.record(Atmosphere3D::plume_with(cfg, self.dry)?, out)
        } else {
            self.record(Atmosphere::plume_with(cfg, self.dry)?, out)
        }
    }

    fn record<F: physis_sim::weather::Wind>(
        &self,
        mut air: physis_sim::weather::Convection<F>,
        out: &mut Recorder,
    ) -> Result<String, String> {
        let n = air.config().n;
        let layer = air.cells().len() / n;
        let (dim, units, extra_axis) = if self.volume {
            ("³", "kg", "y_m,")
        } else {
            ("²", "kg/m", "")
        };
        let water = air.water();
        let energy = air.moist_static_energy();
        let dx = air.config().side / n as f64;
        let mut steps = 0;
        let mut highest_cloud = 0_f64;
        let mut highest_rain = 0_f64;
        let frozen = if self.ice {
            ",ice_kg_kg,snow_kg_kg"
        } else {
            ""
        };
        let mut highest_snow = 0_f64;
        out.row(format_args!(
            "time_s,x_m,{extra_axis}height_m,temperature_K,smoke,vapor_kg_kg,cloud_kg_kg,rain_kg_kg{frozen}"
        ))?;
        for frame in 0..=self.frames {
            if frame > 0 {
                steps += air.step(self.duration / f64::from(self.frames))?
            }
            let winter = air.frozen();
            for (i, c) in air.cells().iter().enumerate() {
                highest_cloud = highest_cloud.max(c.cloud);
                highest_rain = highest_rain.max(c.rain);
                if let Some(f) = winter {
                    highest_snow = highest_snow.max(f[i].snow);
                }
                if out.enabled() {
                    let x = (0.5 + (i % n) as f64) * dx;
                    let z = (0.5 + (i / layer) as f64) * dx;
                    let time = air.time();
                    let cold = winter
                        .map(|f| format!(",{},{}", f[i].ice, f[i].snow))
                        .unwrap_or_default();
                    if self.volume {
                        let y = (0.5 + (i / n % n) as f64) * dx;
                        out.row(format_args!(
                            "{time},{x},{y},{z},{},{},{},{},{}{cold}",
                            c.temperature, c.smoke, c.vapor, c.cloud, c.rain
                        ))?;
                    } else {
                        out.row(format_args!(
                            "{time},{x},{z},{},{},{},{},{}{cold}",
                            c.temperature, c.smoke, c.vapor, c.cloud, c.rain
                        ))?;
                    }
                }
            }
        }
        let smoke = air.cells().iter().map(|c| c.smoke).sum::<f64>();
        let smoke_report = if smoke > 0. {
            let height = air
                .cells()
                .iter()
                .enumerate()
                .map(|(i, c)| c.smoke * (0.5 + (i / layer) as f64) * dx)
                .sum::<f64>()
                / smoke;
            format!("mean smoke height {height:.3} m")
        } else {
            "no smoke".to_owned()
        };
        let joules = if self.volume { "J" } else { "J/m" };
        let water_error = air.water() + air.fallout() - water - air.surface_water();
        let energy_error = air.moist_static_energy()
            - energy
            - air.surface_energy()
            - air.solar_energy()
            - air.longwave_energy();
        let snow = if self.ice {
            format!(
                "\npeak snow {highest_snow:.6e} kg/kg | snow on ground {:.6e} {units}",
                air.snow_fallout()
            )
        } else {
            String::new()
        };
        let solar = air.solar_energy();
        let reflected = air.reflected_energy();
        let infrared = air.longwave_energy();
        Ok(format!(
            "weather | {n}{dim} cells | {steps} wind steps | {:.3} s\n{smoke_report} | sampled peak cloud {highest_cloud:.6e} kg/kg | rain {highest_rain:.6e} kg/kg\nwater on ground {:.6e} {units} | surface vapour {:.6e} {units} | water balance error {water_error:.3e} {units}\nsurface energy {:.6e} {joules} | sunlight absorbed {solar:.6e} {joules} | reflected {reflected:.6e} {joules} | net infrared {infrared:.6e} {joules} | moist static energy balance error {energy_error:.3e} {joules}{snow}",
            air.time(),
            air.fallout(),
            air.surface_water(),
            air.surface_energy()
        ))
    }
}
