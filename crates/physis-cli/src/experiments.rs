//! Shared runtime for standalone experiment declarations and direct commands.
use crate::backend::{self, BackendRequest, Resolution};
use clap::{Args, FromArgMatches, Subcommand};
use physis_physir::check::experiment::{Plan, Value};
use physis_sim::gas::{FiniteRate, Gas, Species};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

mod electrothermal;
mod exchange;
mod fields;
mod flood;
mod frame;
mod mechanics;
mod truss;
mod waves;

#[derive(Debug, Args)]
pub(super) struct Simulation {
    /// Save numerical samples to a new CSV file, including the initial state
    #[arg(long, global = true)]
    csv: Option<PathBuf>,
    /// Computation backend. Wave and acoustics support GPU execution
    #[arg(long, global = true, value_enum, default_value_t = BackendRequest::Cpu)]
    backend: BackendRequest,
    #[command(subcommand)]
    model: Model,
}

#[derive(Debug, Subcommand)]
enum Model {
    /// Model buoyant smoke, clouds and rain in a 2D slice or 3D volume
    Weather(fields::Weather),
    /// Exchange heat between two compiled field programs
    Exchange(exchange::Options),
    /// Couple resistive heating and temperature-dependent electrical conduction
    Electrothermal(electrothermal::Options),
    /// Solve the voltage and static electric field between plates
    Plates(fields::Plates),
    /// Propagate sound or a scalar light pulse through two slits
    Acoustics(waves::Waves),
    /// Propagate a pulse of electric and magnetic fields
    Wave(fields::Wave),
    /// Trace a light ray through glass or off a mirror
    Optics(fields::Optics),
    /// Inspect OBJ or STL triangles and optionally convert a solid to grid cells
    Mesh(mechanics::MeshOptions),
    /// Simulate spheres, boxes and rotating meshes in three dimensions
    Collide(Box<mechanics::ContactOptions>),
    /// Drop liquid into a tank using 3D free-surface particles
    Splash(mechanics::SplashOptions),
    /// Release water into a basin with an optional island and moving shoreline
    Flood(flood::Flood),
    /// Solve 3D beam bending, twist and the first elastic buckling mode
    Frame(frame::Options),
    /// Integrate a pin-jointed structure with optional plasticity and damage
    Truss(Box<truss::Options>),
    /// Expand a hot sphere of gas in a sealed 1 m cube
    Blast(Blast),
}

#[derive(Debug, Args)]
struct Blast {
    /// Number of cells per axis
    #[arg(long, default_value_t=20, value_parser=clap::value_parser!(u32).range(8..=128))]
    grid: u32,
    /// Enable an idealized one-step premixed reaction in hot gas
    #[arg(long)]
    combustion: bool,
    /// Initial pressure inside the sphere divided by ambient pressure
    #[arg(long, default_value_t = 8.0)]
    ratio: f64,
    /// Simulated seconds
    #[arg(long, default_value_t = 0.0006)]
    duration: f64,
    /// Equal output intervals, each may use many internal solver steps
    #[arg(long, default_value_t=12,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,

    /// Track fuel and oxidizer separately with temperature-dependent reaction rates
    #[arg(long, conflicts_with = "combustion")]
    finite_rate: bool,
    /// Initial fuel mass fraction (default 0.4 in finite-rate mode)
    #[arg(long, requires = "finite_rate")]
    fuel: Option<f64>,
    /// Initial oxidizer mass fraction (default 0.4 in finite-rate mode)
    #[arg(long, requires = "finite_rate")]
    oxidizer: Option<f64>,
    /// Lifetime in seconds of an intermediate that releases half the heat
    #[arg(long, requires = "finite_rate")]
    intermediate_time: Option<f64>,
    /// Common species diffusivity in m²/s. Requires a reaction
    #[arg(long, default_value_t = 0.)]
    species_diffusion: f64,
    /// Kinematic molecular viscosity in m²/s
    #[arg(long, default_value_t = 0.)]
    viscosity: f64,
    /// Smagorinsky subgrid coefficient (0 disables turbulent viscosity)
    #[arg(long, default_value_t = 0.)]
    smagorinsky: f64,
    /// Use limited linear MUSCL-Hancock reconstruction for pressure waves
    #[arg(long)]
    muscl: bool,
    /// Separate fuel and oxidizer on opposite sides of the midplane
    #[arg(long, requires = "finite_rate")]
    separated: bool,
    /// Gas thermal conductivity in W/(m K)
    #[arg(long, default_value_t = 0.)]
    conductivity: f64,
    /// Grey absorption coefficient in 1/m
    #[arg(long, default_value_t = 0.)]
    absorption: f64,
    /// Surrounding temperature for radiative exchange in K
    #[arg(long, default_value_t = 290.)]
    background: f64,
}

/// Stream samples without keeping a potentially large grid history in memory.
/// Use exclusive creation so a failed simulation cannot destroy an input.
struct Recorder {
    path: Option<PathBuf>,
    writer: Option<BufWriter<File>>,
}

impl Recorder {
    fn enabled(&self) -> bool {
        self.path.is_some()
    }

    fn row(&mut self, args: std::fmt::Arguments<'_>) -> Result<(), String> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if self.writer.is_none() {
            let file =
                File::create_new(path).map_err(|e| format!("create {}: {e}", path.display()))?;
            self.writer = Some(BufWriter::new(file));
        }
        writeln!(self.writer.as_mut().unwrap(), "{args}")
            .map_err(|e| format!("write {}: {e}", path.display()))
    }
}

/// Lower already checked SI values through the same argument schema as a
/// direct simulation. Only schema-defined names can become options. All
/// paths are literal data and CSV destinations must come from the caller.
fn from_plan(path: &std::path::Path, plan: Plan) -> Result<Simulation, String> {
    let parent = path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let mut args = vec![OsString::from("simulate"), OsString::from(plan.model)];
    let mut file = None;
    for (name, value) in plan.parameters {
        let key = format!("--{}", name.replace('_', "-"));
        let mut arg = OsString::from(&key);
        match value {
            Value::Flag(false) => continue,
            Value::Flag(true) => {}
            Value::Number(x) => arg.push(format!("={x}")),
            Value::Tuple(xs) => arg.push(format!(
                "={}",
                xs.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )),
            Value::File(p) if name == "file" => {
                file = Some(parent.join(p));
                continue;
            }
            Value::File(p) => {
                arg.push("=");
                arg.push(parent.join(p));
            }
        }
        args.push(arg);
    }
    if let Some(file) = file {
        args.push("--".into());
        args.push(file.into_os_string());
    }
    let matches = Simulation::augment_args(clap::Command::new("simulate"))
        .try_get_matches_from(args)
        .map_err(|e| e.to_string())?;
    Simulation::from_arg_matches(&matches).map_err(|e| e.to_string())
}

pub(super) fn run_module(
    path: &std::path::Path,
    mut plan: Plan,
    options: crate::RunOptions<'_>,
) -> u8 {
    if options.tiles.is_some()
        || options.amr_max_level.is_some()
        || options.upscale.is_some()
        || options.spatial.is_some()
        || options.field.is_some()
        || options.export.requested()
        || options.export.png_size.is_some()
        || options.export.pvd_every.is_some()
    {
        eprintln!(
            "error: experiment modules support --csv, --json, --backend and applicable --grid or --steps overrides"
        );
        return 2;
    }
    if let Some(n) = options.steps
        && let Err(e) = plan.override_count("steps", n as usize)
    {
        eprintln!("error: {e}");
        return 2;
    }
    let model = plan.model.clone();
    let mut simulation = match from_plan(path, plan) {
        Ok(simulation) => simulation,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    simulation.backend = options.backend;
    simulation.csv = options.csv;
    simulation.execute(options.json.then_some(model.as_str()))
}

impl Simulation {
    pub(super) fn run(&self) -> u8 {
        self.execute(None)
    }

    fn execute(&self, json_model: Option<&str>) -> u8 {
        let device = if matches!(self.model, Model::Wave(_) | Model::Acoustics(_)) {
            match backend::resolve(self.backend, physis_gpu::Device::new) {
                Ok(Resolution::Gpu(device)) => Some(device),
                Ok(Resolution::Cpu { note }) => {
                    if let Some(message) = note {
                        eprintln!("note: {message}");
                    }
                    None
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return 3;
                }
            }
        } else if self.backend == BackendRequest::Gpu {
            eprintln!("error: --backend gpu is available for wave and acoustics");
            return 3;
        } else {
            None
        };
        let mut out = Recorder {
            path: self.csv.clone(),
            writer: None,
        };
        let result = self
            .simulate(&mut out, device.as_deref())
            .and_then(|summary| {
                if let Some(writer) = &mut out.writer {
                    writer.flush().map_err(|e| format!("flush CSV: {e}"))?
                }
                Ok(summary)
            });
        match result {
            Ok(summary) => {
                let backend = if device.is_some() { "gpu" } else { "cpu" };
                if let Some(model) = json_model {
                    println!(
                        r#"{{"solver":"{model}","backend":"{backend}","report":{}}}"#,
                        crate::json_string(&summary)
                    );
                } else {
                    println!("{summary}");
                    if matches!(self.model, Model::Wave(_) | Model::Acoustics(_)) {
                        println!("backend: {backend}");
                    }
                }
                0
            }
            Err(e) => {
                if let (Some(path), Some(writer)) = (&out.path, out.writer.take()) {
                    drop(writer);
                    let _ = std::fs::remove_file(path);
                }
                eprintln!("error: {e}");
                1
            }
        }
    }

    fn simulate(
        &self,
        out: &mut Recorder,
        device: Option<&physis_gpu::Device>,
    ) -> Result<String, String> {
        match &self.model {
            Model::Exchange(opt) => opt.run(out),
            Model::Electrothermal(opt) => opt.run(out),
            Model::Weather(opt) => opt.run(out),
            Model::Plates(opt) => opt.run(out),
            Model::Acoustics(opt) => opt.run(out, device),
            Model::Wave(opt) => opt.run(out, device),
            Model::Optics(opt) => opt.run(out),
            Model::Mesh(opt) => opt.run(out),
            Model::Collide(opt) => opt.run(out),
            Model::Splash(opt) => opt.run(out),
            Model::Flood(opt) => opt.run(out),
            Model::Frame(opt) => opt.run(out),
            Model::Truss(opt) => opt.run(out),
            Model::Blast(opt) => opt.run(out),
        }
    }
}

impl Blast {
    fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let Self {
            grid,
            ratio,
            duration,
            frames,
            combustion,
            finite_rate,
            fuel,
            oxidizer,
            species_diffusion,
            viscosity,
            smagorinsky,
            muscl,
            intermediate_time,
            separated,
            conductivity,
            absorption,
            background,
        } = *self;
        let n = grid as usize;
        let law = FiniteRate::default();
        // Use the same sphere volume and initial energy in every mode so
        // switching off a reactant isolates the effect of chemistry.
        let mut gas = Gas::averaged_blast(n, ratio)?.with_viscosity(viscosity, smagorinsky)?;
        if muscl {
            gas = gas.with_muscl()?;
        }
        if finite_rate {
            let mixture = Species {
                fuel: fuel.unwrap_or(0.4),
                oxidizer: oxidizer.unwrap_or(0.4),
                products: 0.,
            };
            gas = gas.with_finite_rate(law, |[i, _, _]| {
                if !separated {
                    mixture
                } else if i < n / 2 {
                    Species {
                        oxidizer: 0.,
                        ..mixture
                    }
                } else {
                    Species {
                        fuel: 0.,
                        ..mixture
                    }
                }
            })?;
        } else if combustion {
            // Illustrative parameters for a generic gas, with a finite energy
            // reserve. They do not represent a calibrated fuel.
            gas = gas.with_combustion(
                physis_sim::gas::Combustion {
                    gas_constant: 287.,
                    ignition: 500.,
                    burn_time: 0.0001,
                    heat: 250_000.,
                },
                |_| 1.,
            )?;
        }
        if let Some(time) = intermediate_time {
            gas = gas.with_intermediate(time, 0.5)?;
        }
        if species_diffusion != 0. {
            gas = gas.with_species_diffusion(species_diffusion)?;
        }
        let exchange = conductivity != 0. || absorption != 0.;
        if exchange || background != 290. {
            gas = gas.with_heat_transfer(physis_sim::gas::HeatTransfer {
                conductivity,
                absorption,
                background,
                ..Default::default()
            })?;
        }
        let initial = gas.totals();
        let reserve = gas.chemical_energy();
        let extra = if intermediate_time.is_some() {
            ",fuel_kg_m3,oxidizer_kg_m3,products_kg_m3,temperature_K,intermediate_kg_m3"
        } else if finite_rate {
            ",fuel_kg_m3,oxidizer_kg_m3,products_kg_m3,temperature_K"
        } else if combustion {
            ",unburned_kg_m3"
        } else {
            ""
        };
        out.row(format_args!(
            "time_s,x_m,y_m,z_m,density_kg_m3,pressure_Pa,vx_m_s,vy_m_s,vz_m_s{extra}"
        ))?;
        let intervals = if out.enabled() { frames } else { 0 };
        let steps = gas.step_sampled(duration, intervals, &mut |gas| {
            let center = |i: usize| (i as f64 + 0.5) / n as f64;
            for (i, cell) in gas.cells().enumerate() {
                let [u, v, w] = cell.velocity;
                let chemistry = if let Some(species) = gas.species_density(i) {
                    let temperature = cell.pressure / (cell.density * law.gas_constant);
                    let mut composition = format!(
                        ",{},{},{},{temperature}",
                        species.fuel, species.oxidizer, species.products
                    );
                    if let Some(c) = gas.intermediate_density() {
                        use std::fmt::Write;
                        write!(composition, ",{}", c[i]).unwrap();
                    }
                    composition
                } else {
                    gas.unburned_density()
                        .map(|r| format!(",{}", r[i]))
                        .unwrap_or_default()
                };
                out.row(format_args!(
                    "{},{},{},{},{},{},{u},{v},{w}{chemistry}",
                    gas.time(),
                    center(i % n),
                    center(i / n % n),
                    center(i / n / n),
                    cell.density,
                    cell.pressure
                ))?;
            }
            Ok(())
        })?;
        let peak = gas.cells().map(|c| c.pressure).fold(0_f64, f64::max);
        let end = gas.totals();
        let radiation = if exchange {
            format!("\nradiated energy {:.8e} J", gas.radiated_energy())
        } else {
            String::new()
        };
        let pending = gas
            .intermediate_mass()
            .map_or_else(String::new, |mass| format!(" | intermediate {mass:.6e} kg"));
        let release = if let Some(mass) = gas.species_masses() {
            format!(
                "\nfinite-rate combustion | heat released {:.6e} J | fuel {:.6e} kg | oxidizer {:.6e} kg | products {:.6e} kg{pending}",
                gas.heat_released(),
                mass.fuel,
                mass.oxidizer,
                mass.products,
            )
        } else if combustion {
            format!(
                "\ncombustion | heat released {:.6e} J | remaining chemical energy {:.6e} J",
                gas.heat_released(),
                gas.chemical_energy()
            )
        } else {
            String::new()
        };
        Ok(format!(
            "blast | {n}³ cells | {steps} steps | {:.6e} s\npeak pressure {peak:.6e} Pa | relative mass change {:.3e} | relative energy change {:.3e}{release}{radiation}",
            gas.time(),
            end[0] / initial[0] - 1.,
            (end[4] + gas.chemical_energy() + gas.radiated_energy()) / (initial[4] + reserve) - 1.
        ))
    }
}
