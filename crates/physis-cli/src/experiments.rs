//! Direct access to the simulation library from the command line. These
//! commands share no state or implicit solver selection with .phys modules.
use clap::{Args, Subcommand};
use physis_sim::gas::Gas;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

mod fields;
mod mechanics;

#[derive(Debug, Args)]
pub(super) struct Simulation {
    /// Save numerical samples to a new CSV file, including the initial state
    #[arg(long, global = true)]
    csv: Option<PathBuf>,
    #[command(subcommand)]
    model: Model,
}

#[derive(Debug, Subcommand)]
enum Model {
    /// Model buoyant smoke, clouds and rain in a vertical slice
    Weather(fields::Weather),
    /// Solve the voltage and static electric field between plates
    Plates(fields::Plates),
    /// Propagate a pulse of electric and magnetic fields
    Wave(fields::Wave),
    /// Trace a light ray through glass or off a mirror
    Optics(fields::Optics),
    /// Inspect OBJ or STL triangles and optionally convert a solid to grid cells
    Mesh(mechanics::MeshOptions),
    /// Simulate spheres, boxes and fixed obstacles in three dimensions
    Collide(mechanics::ContactOptions),
    /// Drop liquid into a tank using 3D free-surface particles
    Splash(mechanics::SplashOptions),
    /// Expand a hot sphere of gas in a sealed 1 m cube
    Blast {
        /// Number of cells per axis
        #[arg(long, default_value_t=20, value_parser=clap::value_parser!(u32).range(8..=128))]
        grid: u32,
        /// Initial pressure inside the sphere divided by ambient pressure
        #[arg(long, default_value_t = 8.0)]
        ratio: f64,
        /// Simulated seconds
        #[arg(long, default_value_t = 0.0006)]
        duration: f64,
        /// Equal output intervals, each may use many internal solver steps
        #[arg(long, default_value_t=12,value_parser=clap::value_parser!(u32).range(1..=10000))]
        frames: u32,
    },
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

impl Simulation {
    pub(super) fn run(&self) -> u8 {
        let mut out = Recorder {
            path: self.csv.clone(),
            writer: None,
        };
        let result = self.simulate(&mut out).and_then(|summary| {
            if let Some(writer) = &mut out.writer {
                writer.flush().map_err(|e| format!("flush CSV: {e}"))?
            }
            Ok(summary)
        });
        match result {
            Ok(summary) => {
                println!("{summary}");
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

    fn simulate(&self, out: &mut Recorder) -> Result<String, String> {
        match &self.model {
            Model::Weather(opt) => opt.run(out),
            Model::Plates(opt) => opt.run(out),
            Model::Wave(opt) => opt.run(out),
            Model::Optics(opt) => opt.run(out),
            Model::Mesh(opt) => opt.run(out),
            Model::Collide(opt) => opt.run(out),
            Model::Splash(opt) => opt.run(out),
            Model::Blast {
                grid,
                ratio,
                duration,
                frames,
            } => blast(*grid as usize, *ratio, *duration, *frames, out),
        }
    }
}

fn blast(
    n: usize,
    ratio: f64,
    duration: f64,
    frames: u32,
    out: &mut Recorder,
) -> Result<String, String> {
    let mut gas = Gas::blast(n, ratio)?;
    let initial = gas.totals();
    out.row(format_args!(
        "time_s,x_m,y_m,z_m,density_kg_m3,pressure_Pa,vx_m_s,vy_m_s,vz_m_s"
    ))?;
    let mut steps = 0;
    for frame in 0..=frames {
        if frame > 0 {
            steps += gas.step(duration / f64::from(frames))?
        }
        if out.enabled() {
            let center = |i: usize| (i as f64 + 0.5) / n as f64;
            for (i, cell) in gas.cells().enumerate() {
                let [u, v, w] = cell.velocity;
                out.row(format_args!(
                    "{},{},{},{},{},{},{u},{v},{w}",
                    gas.time(),
                    center(i % n),
                    center(i / n % n),
                    center(i / n / n),
                    cell.density,
                    cell.pressure
                ))?;
            }
        }
    }
    let peak = gas.cells().map(|c| c.pressure).fold(0_f64, f64::max);
    let end = gas.totals();
    Ok(format!(
        "blast | {n}³ cells | {steps} steps | {:.6e} s\npeak pressure {peak:.6e} Pa | relative mass change {:.3e} | relative energy change {:.3e}",
        gas.time(),
        end[0] / initial[0] - 1.,
        end[4] / initial[4] - 1.
    ))
}
