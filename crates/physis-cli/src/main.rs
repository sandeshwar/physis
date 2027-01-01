use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{CommandFactory, Parser, Subcommand};
use clap_complete::{Shell, generate};
use physis_physir::check::{CheckDiagnostic, diagnose};
use physis_physir::{Diagnostic, Severity, check::check as check_items};
use physis_syntax::{ParseError, format, parse};

use crate::backend::{BackendRequest, Resolution};

mod backend;
mod blocks;
pub use physis_runtime::constitutive;
mod environment;
mod experiments;
mod export;
mod gpu;
mod gpu_equations;
pub use physis_runtime::lower;
mod profile;
mod region;
pub use physis_runtime::simulate;
mod solid;
mod study;
mod upscale;

#[derive(Debug, Parser)]
#[command(
    name = "physis",
    version,
    about = "Compiler and runtime for the Physis language"
)]
struct Cli {
    /// Write timing and available process resource measurements to stderr as JSON
    #[arg(long, global = true)]
    profile_run: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Run a coupled coastal mountain, atmosphere, flight, seismic and marine scenario
    Environment(environment::Args),
    /// Solve a scalar heat law on a boundary-conforming tetrahedral mesh
    Solid(solid::Args),
    /// Run a physical simulation or inspect a mesh
    Simulate(experiments::Simulation),
    /// Type-check a Physis module
    Check {
        /// Path to the Physis module to check
        file: PathBuf,
        /// Print the diagnostics as one JSON object
        #[arg(long)]
        json: bool,
    },
    /// Compile a module and show the solver plan without taking a step
    Compile {
        file: PathBuf,
        /// Override the number of cells along each axis
        #[arg(long)]
        grid: Option<usize>,
        /// Restrict a 3D equation system to a closed OBJ or STL solid in metres
        #[arg(long, value_name = "PATH")]
        region_mesh: Option<PathBuf>,
        /// After the plan, explain the declared fields, laws and
        /// solve clauses (and, for equation systems, the compiled
        /// per-field operators and integrator). Default output is
        /// unchanged when this flag is absent.
        #[arg(long)]
        explain: bool,
    },
    /// Reformat a Physis module
    Fmt {
        /// Path to the Physis module to reformat
        file: PathBuf,
        /// Check that the file is already canonically formatted without printing it
        #[arg(long)]
        check: bool,
    },
    /// Run the simulation described by a Physis module
    Run {
        /// Path to the Physis module to run
        file: PathBuf,
        /// Stop after this many time steps instead of running the horizon
        #[arg(long)]
        steps: Option<u32>,
        /// Print the report as one JSON object
        #[arg(long)]
        json: bool,
        /// Execution backend: prefer a GPU with `auto`, or require one with `gpu`
        #[arg(long, value_enum, default_value_t = BackendRequest::Auto)]
        backend: BackendRequest,
        /// Cells per axis (the longest box axis on the 3D spatial solver),
        /// overriding the grid chosen from the adaptive range
        #[arg(long)]
        grid: Option<usize>,
        /// Restrict a 3D equation system to a closed OBJ or STL solid in metres
        #[arg(long, value_name = "PATH")]
        region_mesh: Option<PathBuf>,
        /// Decompose the 2D or 3D conduction thermal grid into bricks and step
        /// it with the tiled schedule (two counts for 2D, three for 3D)
        #[arg(long, num_args = 2..=3, value_names = ["BX", "BY", "BZ"], conflicts_with = "amr")]
        tiles: Option<Vec<usize>>,
        /// Run the 2D or 3D conduction thermal path with adaptive brick refinement
        #[arg(long, conflicts_with = "tiles")]
        amr: bool,
        /// Finest level `--amr` may split a brick to
        #[arg(long, requires = "amr")]
        amr_max_level: Option<u8>,
        /// Run the 2D or 3D conduction path as a steady upscaled solve, with
        /// `K` fine cells per coarse effective cell
        #[arg(long, value_name = "K", conflicts_with_all = ["amr", "tiles"])]
        upscale: Option<usize>,
        /// Zoom coarse cells whose gradient magnitude exceeds this threshold
        /// (default: 1.0 in unit-box coordinates)
        #[arg(long, value_name = "GRADIENT", requires = "upscale")]
        zoom_threshold: Option<f64>,
        /// Run the unsteady upscaling zoom runtime instead of the steady
        /// comparison, with `--upscale K` as the fine-to-coarse ratio
        #[arg(long, requires = "upscale")]
        zoom_runtime: bool,
        /// Run the MPM path (automatic when a `SoftBody` is declared)
        #[arg(long)]
        mpm: bool,
        /// Run a 3D reaction module on the 3D spatial compartment solver
        #[arg(long)]
        spatial: bool,
        /// Run the 3D spatial reaction solver in its exact hybrid continuum
        /// limit (threshold 1 molecule; the default)
        #[arg(long, conflicts_with = "spatial_tau")]
        spatial_exact: bool,
        /// Run the 3D spatial reaction solver with every cell stochastic and
        /// tau-leaping
        #[arg(long, conflicts_with = "spatial_exact")]
        spatial_tau: bool,
        /// Choose the scene of a module with several of them
        #[arg(long, value_name = "NAME")]
        scene: Option<String>,
        /// Save samples from an experiment module to a new CSV file
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Select the scalar field to export for a compiled equation system
        #[arg(long)]
        field: Option<String>,
        /// Write the final scalar field as a VTK XML image (.vti)
        #[arg(long, value_name = "PATH")]
        vti: Option<PathBuf>,
        /// Write the final 2D scalar field as an annotated PNG figure
        #[arg(long, value_name = "PATH")]
        png: Option<PathBuf>,
        /// Outer PNG canvas size, e.g. 1024x768
        #[arg(long, value_name = "WxH")]
        png_size: Option<String>,
        /// Write a .vti frame series indexed by a .pvd in this directory
        #[arg(long, value_name = "DIR")]
        pvd: Option<PathBuf>,
        /// Write a PVD frame every N steps (default: the final frame only)
        #[arg(long, value_name = "N")]
        pvd_every: Option<usize>,
        /// Write a runtime checkpoint JSON after a successful run
        /// (equation programs only; other run kinds are rejected)
        #[arg(long, value_name = "PATH")]
        checkpoint_out: Option<PathBuf>,
    },
    /// Validate and inspect a checkpoint written by `run --checkpoint-out`, or
    /// continue an equation run from it with `--model`
    ///
    /// Without --model this validates and reports the checkpoint only; it
    /// does not re-run or continue the simulation, and solver-specific
    /// continuation without a model uses the physis-runtime library
    /// (`Checkpoint::from_json` plus a session).
    ///
    /// With --model, the checkpoint must have solver_id `physis-equations`.
    /// The model is compiled fresh and the per-field checkpoint values
    /// (excluding the synthetic `values` entry) seed a continuation from the
    /// checkpoint time to the model horizon, however many steps that takes.
    /// A checkpoint already at the horizon reports already complete and exits
    /// 0 without running, and one past it is an error (exit 2). --json prints
    /// the same JSON report as `run --json` for the continuation leg and
    /// requires --model.
    Resume {
        /// Path to the checkpoint JSON file
        file: PathBuf,
        /// Compile this Physis equation model and continue the checkpointed
        /// run from the checkpoint fields to the model horizon
        #[arg(long, value_name = "PATH")]
        model: Option<PathBuf>,
        /// Print the continuation report as one JSON object (requires --model)
        #[arg(long)]
        json: bool,
    },
    /// Parse, check and compile a module without stepping, and print
    /// declaration counts (fields, laws, solve clauses)
    ///
    /// Exits nonzero when parsing, checking or lowering fails.
    Verify {
        /// Path to the Physis module to verify
        file: PathBuf,
    },
    /// Grid-refinement study for an equation program: run at each
    /// --grids count, report the observable error proxy against the
    /// finest grid and fit an observed order where determined
    ///
    /// Only compiled equation programs are supported; the observable
    /// defaults to the first declared field mean. A fitted order
    /// needs at least three grids (two positive error proxies).
    Converge {
        /// Path to the Physis module to run
        file: PathBuf,
        /// Comma-separated cells per axis, e.g. 4,8,16
        #[arg(long)]
        grids: String,
        /// Field whose final mean is the observable (default: first declared field)
        #[arg(long)]
        observable: Option<String>,
    },
    /// Monte Carlo uncertainty study for an equation program
    ///
    /// --param NAME=VALUE±SIGMA perturbs the named field by rewriting
    /// its plain numeric literal initial value (for example 1<m>) in
    /// the AST for each seeded Gaussian sample, then re-lowers and
    /// re-runs the model. Fields whose initial value is a compound
    /// expression are rejected explicitly. The observable defaults
    /// to the perturbed field.
    Uncertainty {
        /// Path to the Physis module to run
        file: PathBuf,
        /// Parameter to perturb, as NAME=VALUE±SIGMA
        #[arg(long, value_name = "NAME=VALUE±SIGMA")]
        param: String,
        /// Number of Monte Carlo samples
        #[arg(long, default_value_t = 16)]
        samples: usize,
        /// Seed for the Gaussian draws
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Field whose final mean is summarized (default: the perturbed field)
        #[arg(long)]
        observable: Option<String>,
    },
    /// Parameter sweep for an equation program
    ///
    /// --param NAME=VAL1,VAL2,... rewrites the named field
    /// plain numeric literal initial value for each value,
    /// then re-runs the model. Equation programs only,
    /// plain-literal initials only, CPU in-process runs.
    /// The observable defaults to the perturbed field.
    Sweep {
        /// Path to the Physis module to run
        file: PathBuf,
        /// Parameter values as NAME=VAL1,VAL2,...
        #[arg(long, value_name = "NAME=VAL1,VAL2,...")]
        param: String,
        /// Field whose final mean is printed (default: the perturbed field)
        #[arg(long)]
        observable: Option<String>,
    },
    /// BFGS optimisation of an equation program objective
    ///
    /// Repeat --param NAME=INIT for 1 to 3 params (or use
    /// --param NAME with --initial VALUE), set --objective
    /// and --mode minimize|maximize. Each field must have a
    /// plain numeric literal initial value. --bounds LO:HI
    /// may be repeated, one per param in order; guesses and
    /// results are clamped to bounds, with a simple quadratic
    /// penalty outside them. Equation
    /// programs only, plain-literal initials only, CPU
    /// in-process runs.
    Optimize {
        /// Path to the Physis module to run
        file: PathBuf,
        /// Parameter to tune, as NAME=INIT (repeatable, 1 to 3)
        #[arg(long = "param", required = true, value_name = "NAME=INIT")]
        param: Vec<String>,
        /// Initial guess for a --param NAME without =INIT (repeatable)
        #[arg(long = "initial", value_name = "VALUE", allow_hyphen_values = true)]
        initial: Vec<f64>,
        /// Field whose final mean is the objective
        #[arg(long)]
        objective: String,
        /// Optimisation direction: minimize or maximize
        #[arg(long, value_name = "minimize|maximize")]
        mode: String,
        /// Bounds LO:HI per param in order (repeatable)
        #[arg(long = "bounds", value_name = "LO:HI", allow_hyphen_values = true)]
        bounds: Vec<String>,
        /// BFGS gradient tolerance (default: 1e-6)
        #[arg(long, value_name = "T", allow_hyphen_values = true)]
        tolerance: Option<f64>,
    },
    /// Compare an equation program against measurements in a CSV dataset
    ///
    /// The dataset has the header field,value,uncertainty and one
    /// row per measurement; each row prediction is the final mean
    /// of the row field from one run of the model.
    Validate {
        /// Path to the Physis module to run
        file: PathBuf,
        /// CSV dataset with columns field,value,uncertainty
        #[arg(long, value_name = "PATH")]
        dataset: PathBuf,
        /// Require every dataset row to name this field
        #[arg(long)]
        observable: Option<String>,
    },
    /// Print the recorded scientific benchmark baselines from
    /// docs/benchmarks.json (found by walking up from the current
    /// directory); --check also runs the xtask bench check and
    /// propagates its exit code
    Benchmark {
        /// Benchmark suite (only 'scientific' is available)
        #[arg(long, default_value = "scientific")]
        suite: String,
        /// Also run cargo run --release -p xtask -- bench --check
        #[arg(long)]
        check: bool,
    },
    /// Inspect a checkpoint JSON, a JSON run report, or a Zarr
    /// directory (a directory containing zarr.json)
    Inspect {
        /// Checkpoint or report JSON file, or Zarr directory
        target: PathBuf,
    },
    /// Inspect a mesh file and report its quality diagnostics
    ///
    /// OBJ and STL files are reported as triangular surface meshes,
    /// Gmsh `.msh` files as tetrahedral meshes, and STEP files report
    /// their CARTESIAN_POINT count and bounding box.
    Mesh {
        /// Path to the mesh file (.obj, .stl, .msh, or .step/.stp)
        file: PathBuf,
    },
    /// List or show materials from the builtin materials library
    Materials {
        #[command(subcommand)]
        command: MaterialsCommand,
    },
    /// Print a shell completion script to stdout
    Completions {
        /// Shell to generate completions for
        #[arg(value_enum)]
        shell: Shell,
    },
}

#[derive(Debug, Subcommand)]
enum MaterialsCommand {
    /// List every builtin material (id, name, class, revision)
    List,
    /// Show one builtin material and its properties
    Show {
        /// Material id, for example `structural_steel`
        id: String,
        /// Evaluate each property at this temperature in kelvin
        #[arg(long, value_name = "K")]
        temperature: Option<f64>,
    },
    /// Show friction and bounce for two builtin materials in contact
    Pair {
        /// Material id, for example `structural_steel`
        first: String,
        /// Material id of the other side; the order does not matter
        second: String,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let _profile = cli.profile_run.then(profile::Profile::start);
    let status = match &cli.command {
        Command::Environment(args) => args.run(),
        Command::Solid(args) => args.run(),
        Command::Simulate(simulation) => simulation.run(),
        Command::Check { file, json } => check(file, *json),
        Command::Compile {
            file,
            grid,
            region_mesh,
            explain,
        } => compile(file, *grid, region_mesh.as_deref(), *explain),
        Command::Fmt { file, check } => fmt(file, *check),
        Command::Run {
            file,
            steps,
            json,
            backend,
            grid,
            region_mesh,
            tiles,
            amr,
            amr_max_level,
            upscale,
            zoom_threshold,
            zoom_runtime,
            mpm,
            spatial,
            spatial_exact,
            spatial_tau,
            scene,
            field,
            csv,
            vti,
            png,
            png_size,
            pvd,
            pvd_every,
            checkpoint_out,
        } => {
            let parsed_size = match png_size.as_deref().map(parse_pixel_size).transpose() {
                Ok(size) => size,
                Err(error) => {
                    eprintln!("error: {error}");
                    return ExitCode::from(2);
                }
            };
            let spatial_flag = if *spatial_tau {
                Some("--spatial-tau")
            } else if *spatial_exact {
                Some("--spatial-exact")
            } else if *spatial {
                Some("--spatial")
            } else {
                None
            };
            run(
                file,
                RunOptions {
                    steps: *steps,
                    json: *json,
                    backend: *backend,
                    scene: scene.as_deref(),
                    field: field.as_deref(),
                    csv: csv.clone(),
                    grid: *grid,
                    region_mesh: region_mesh.as_deref(),
                    tiles: tiles.clone(),
                    amr_max_level: amr.then(|| amr_max_level.unwrap_or(1)),
                    upscale: *upscale,
                    zoom_threshold: *zoom_threshold,
                    zoom_runtime: *zoom_runtime,
                    mpm: *mpm,
                    spatial: spatial_flag,
                    spatial_engine: if *spatial_tau {
                        simulate::SpatialEngine::Tau
                    } else {
                        simulate::SpatialEngine::Exact
                    },
                    checkpoint_out: checkpoint_out.clone(),
                    export: export::ExportOptions {
                        vti: vti.clone(),
                        png: png.clone(),
                        png_size: parsed_size,
                        pvd: pvd.clone(),
                        pvd_every: *pvd_every,
                    },
                },
            )
        }
        Command::Resume { file, model, json } => resume(file, model.as_deref(), *json),
        Command::Verify { file } => study::verify(file),
        Command::Converge {
            file,
            grids,
            observable,
        } => study::converge(file, grids, observable.as_deref()),
        Command::Uncertainty {
            file,
            param,
            samples,
            seed,
            observable,
        } => study::uncertainty(file, param, *samples, *seed, observable.as_deref()),
        Command::Sweep {
            file,
            param,
            observable,
        } => study::sweep(file, param, observable.as_deref()),
        Command::Optimize {
            file,
            param,
            initial,
            objective,
            mode,
            bounds,
            tolerance,
        } => study::optimize(file, param, initial, objective, mode, bounds, *tolerance),
        Command::Validate {
            file,
            dataset,
            observable,
        } => study::validate(file, dataset, observable.as_deref()),
        Command::Benchmark { suite, check } => study::benchmark(suite, *check),
        Command::Inspect { target } => study::inspect_target(target),
        Command::Mesh { file } => mesh_report(file),
        Command::Materials { command } => materials_command(command),
        Command::Completions { shell } => completions(*shell),
    };
    ExitCode::from(status)
}

/// Validate a checkpoint file and report it, or continue its equation
/// run when a model is supplied.
///
/// Bare form is restart validation/inspection only: it does not re-run
/// or continue the simulation. Solver-specific continuation without a
/// model uses the physis-runtime library (`Checkpoint::from_json` plus
/// a session).
///
/// With `model`, the checkpoint must come from `physis-equations`, the
/// model is compiled fresh at its default grid, and the per-field
/// checkpoint values (excluding the synthetic `values` entry) seed a
/// continuation at the checkpoint time for the remaining nominal steps
/// to the model horizon. Model/checkpoint mismatches exit with status 2.
fn resume(path: &Path, model: Option<&Path>, json: bool) -> u8 {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("physis: {}: {error}", path.display());
            return 2;
        }
    };
    let checkpoint = match physis_runtime::Checkpoint::from_json(&text) {
        Ok(checkpoint) => checkpoint,
        Err(error) => {
            eprintln!("error: {error}");
            return 1;
        }
    };
    let Some(model_path) = model else {
        if json {
            eprintln!(
                "error: --json requires --model <file.phys>; bare resume only validates and reports a checkpoint"
            );
            return 2;
        }
        println!("solver_id: {}", checkpoint.solver_id);
        println!("format_version: {}", checkpoint.format_version);
        println!("step: {}", checkpoint.step);
        println!("time: {}", checkpoint.time);
        println!("rng_state: {}", checkpoint.rng_state);
        for (name, values) in &checkpoint.fields {
            println!("field {name}: {} values", values.len());
        }
        println!("pending_events: {}", checkpoint.pending_events.len());
        return 0;
    };
    if checkpoint.solver_id != "physis-equations" {
        eprintln!(
            "error: checkpoint solver_id '{}' is not 'physis-equations'; --model resume only supports physis-equations checkpoints",
            checkpoint.solver_id
        );
        return 2;
    }
    let per_field: Vec<(String, Vec<f64>)> = checkpoint
        .fields
        .iter()
        .filter(|(name, _)| name != "values")
        .cloned()
        .collect();
    if per_field.is_empty() {
        eprintln!(
            "error: checkpoint {} has no per-field values to resume from (only the synthetic 'values' entry, or none); cannot continue with --model {}",
            path.display(),
            model_path.display()
        );
        return 2;
    }
    let config = match checked_config(model_path, None, false, None) {
        Ok(Program::Experiment(_)) => {
            eprintln!(
                "error: --model {} is an experiment module, not a compiled equation program",
                model_path.display()
            );
            return 2;
        }
        Ok(Program::Blocks(_)) => {
            eprintln!(
                "error: --model {} holds building blocks, not a compiled equation program",
                model_path.display()
            );
            return 2;
        }
        Ok(Program::Solver(config)) => *config,
        Err(status) => return status,
    };
    let lower::Config::Equations(eq_config) = &config else {
        eprintln!(
            "error: --model {} lowers to {}, not a compiled equation program; resume --model only supports equation programs",
            model_path.display(),
            config_kind(&config)
        );
        return 2;
    };
    // Only the clock says how far a run got: stability-limited programs take
    // more steps than their nominal count.
    let horizon = eq_config.program.duration();
    let rounding = 8.0 * f64::EPSILON * horizon;
    if !checkpoint.time.is_finite() || checkpoint.time > horizon + rounding {
        eprintln!(
            "error: checkpoint time {} s is already past horizon: model {} runs for {horizon} s",
            checkpoint.time,
            model_path.display()
        );
        return 2;
    }
    if checkpoint.time >= horizon - rounding {
        println!(
            "already complete: checkpoint is at time {} of {horizon} s (step {}); nothing to run",
            checkpoint.time, checkpoint.step
        );
        return 0;
    }
    let started = Instant::now();
    // The continuation leg runs through the same Session driver as
    // `run` (see `physis_runtime::equations::execute_from_state`):
    // one committed session step per internal equations step, with
    // the leg's accepted-step count named if a step is rejected.
    let mut outcome = match physis_runtime::equations::execute_from_state(
        eq_config,
        &per_field,
        checkpoint.time,
        None,
    ) {
        Ok(outcome) => outcome,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let ran_steps = outcome.steps;
    outcome.elapsed = started.elapsed();
    if json {
        print!("{}", simulate::to_json(&outcome, &config));
    } else {
        println!("resumed from step: {}", checkpoint.step);
        println!("resumed from time: {}", checkpoint.time);
        println!("ran steps: {ran_steps}");
        println!(
            "{}",
            simulate::Report {
                outcome: &outcome,
                config: &config
            }
        );
    }
    0
}

/// Mesh data loaded for `mesh`: a surface, a tetrahedral volume, or the
/// CARTESIAN_POINT coordinates extracted from a STEP file.
enum MeshData {
    Tri(physis_mesh::TriMesh),
    Tet(physis_mesh::TetMesh),
    Points(Vec<physis_mesh::Point>),
}

/// Reads a mesh file, dispatching on its extension (.obj, .stl, .msh,
/// .step/.stp); the physis-mesh readers work on in-memory text or bytes,
/// so the file is read here.
fn read_mesh(path: &Path) -> Result<MeshData, String> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    let read_text = |path: &Path| {
        fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
    };
    match extension.as_deref() {
        Some("obj") => Ok(MeshData::Tri(
            physis_mesh::io::read_obj(&read_text(path)?).map_err(|error| error.to_string())?,
        )),
        Some("stl") => {
            let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(MeshData::Tri(
                physis_mesh::io::read_stl(&bytes).map_err(|error| error.to_string())?,
            ))
        }
        Some("msh") => Ok(MeshData::Tet(
            physis_mesh::io::read_gmsh(&read_text(path)?).map_err(|error| error.to_string())?,
        )),
        Some("step" | "stp") => Ok(MeshData::Points(
            physis_mesh::io::read_step_points(&read_text(path)?)
                .map_err(|error| error.to_string())?,
        )),
        Some(other) => Err(format!(
            "unsupported mesh format '.{other}' for {}; expected .obj, .stl, .msh, .step or .stp",
            path.display()
        )),
        None => Err(format!(
            "cannot determine the mesh format of {}; expected .obj, .stl, .msh, .step or .stp",
            path.display()
        )),
    }
}

/// Reports a mesh file's counts and quality diagnostics as `key: value`
/// lines. Parse and quality failures exit with status 2.
fn mesh_report(path: &Path) -> u8 {
    let data = match read_mesh(path) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    match data {
        MeshData::Points(points) => {
            let (min, max) = match physis_mesh::io::bbox(&points) {
                Ok(bounds) => bounds,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            println!("points: {}", points.len());
            println!("bbox_min: {min:?}");
            println!("bbox_max: {max:?}");
            0
        }
        MeshData::Tri(mesh) => {
            let report = match physis_mesh::quality::surface_quality(&mesh) {
                Ok(report) => report,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            println!("nodes: {}", mesh.nodes.len());
            println!("triangles: {}", report.triangles);
            println!("degenerate_tris: {}", report.degenerate_tris);
            println!("boundary_edges: {}", report.boundary_edges);
            println!("nonmanifold_faces: {}", report.nonmanifold_faces);
            println!("signed_volume: {}", mesh.signed_volume());
            0
        }
        MeshData::Tet(mesh) => {
            let report = match physis_mesh::quality::tet_quality(&mesh) {
                Ok(report) => report,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            println!("nodes: {}", mesh.nodes.len());
            println!("tets: {}", report.elements);
            println!("total_volume: {}", report.total_volume);
            println!("min_volume: {}", report.min_volume);
            println!("max_volume: {}", report.max_volume);
            println!("degenerate: {}", report.degenerate);
            println!("inverted: {}", report.inverted);
            0
        }
    }
}

fn materials_command(command: &MaterialsCommand) -> u8 {
    match command {
        MaterialsCommand::List => materials_list(),
        MaterialsCommand::Show { id, temperature } => materials_show(id, *temperature),
        MaterialsCommand::Pair { first, second } => materials_pair(first, second),
    }
}

fn builtin_materials() -> Result<physis_materials::registry::MaterialLibrary, u8> {
    physis_materials::registry::MaterialLibrary::builtin().map_err(|error| {
        eprintln!("error: {error}");
        2
    })
}

/// Prints one line per builtin material: id, name, class, revision,
/// sorted by id.
fn materials_list() -> u8 {
    let library = match builtin_materials() {
        Ok(library) => library,
        Err(status) => return status,
    };
    let mut ids = library.ids();
    ids.sort_unstable();
    for id in ids {
        match library.get(id) {
            Ok(record) => println!(
                "{} {} {} {}",
                record.id,
                record.name,
                record.class.as_str(),
                record.revision
            ),
            Err(error) => {
                eprintln!("error: {error}");
                return 2;
            }
        }
    }
    0
}

/// Shows one builtin material, optionally evaluating every property at
/// a temperature with `property_at`. A temperature outside the record's
/// range (or an unknown id) exits with status 2 before anything is
/// printed. A property that is only known in a narrower range is reported
/// as not known at that temperature.
fn materials_show(id: &str, temperature: Option<f64>) -> u8 {
    let library = match builtin_materials() {
        Ok(library) => library,
        Err(status) => return status,
    };
    let record = match library.get(id) {
        Ok(record) => record,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    if let Some(temp_k) = temperature
        && let Err(error) = record.validate_at(temp_k, record.min_pressure_pa)
    {
        eprintln!("error: {error}");
        return 2;
    }
    println!("id: {}", record.id);
    println!("name: {}", record.name);
    println!("class: {}", record.class.as_str());
    println!("revision: {}", record.revision);
    println!("source: {}", record.source);
    println!("min_temp_k: {}", record.min_temp_k);
    println!("max_temp_k: {}", record.max_temp_k);
    println!("min_pressure_pa: {}", record.min_pressure_pa);
    println!("max_pressure_pa: {}", record.max_pressure_pa);
    println!("constitutive: {}", record.constitutive);
    println!("notes: {}", record.notes);
    if let Some(temp_k) = temperature {
        println!("temperature_k: {temp_k}");
    }
    println!("properties:");
    for property in &record.properties {
        let value = match temperature {
            None => property.value,
            Some(temp_k) => match record.property_at(&property.name, temp_k) {
                Ok(value) => value,
                Err(error) => {
                    println!("{}: not known ({error})", property.name);
                    continue;
                }
            },
        };
        println!("{}: {value} {}", property.name, property.unit);
        if !property.source.is_empty() {
            println!("  spread: {} {}", property.uncertainty, property.unit);
            if let Some((min, max)) = property.temp_range_k {
                println!("  valid: {min} to {max} K");
            }
            println!("  source: {}", property.source);
        }
    }
    0
}

/// Shows the friction and bounce values of two builtin materials, naming
/// each value the library does not have. Unknown ids exit with status 2.
fn materials_pair(first: &str, second: &str) -> u8 {
    use physis_materials::pairs::{PairLibrary, PairProperty};
    let library = match builtin_materials() {
        Ok(library) => library,
        Err(status) => return status,
    };
    for id in [first, second] {
        if let Err(error) = library.get(id) {
            eprintln!("error: {error}");
            return 2;
        }
    }
    let pairs = match PairLibrary::builtin() {
        Ok(pairs) => pairs,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    println!("pair: {first} + {second}");
    for property in PairProperty::ALL {
        let name = property.as_str();
        match pairs.require(first, second, property) {
            Ok(entry) => {
                println!("{name}: {}", entry.value);
                println!("  spread: {}", entry.uncertainty);
                if let Some((min, max)) = entry.speed_range_m_s {
                    println!("  valid: {min} to {max} m/s");
                }
                println!("  conditions: {}", entry.conditions);
                println!("  source: {}", entry.source);
            }
            Err(_) => println!("{name}: missing"),
        }
    }
    0
}

/// Writes the runtime checkpoint for a completed equation run.
///
/// Session-driven runs carry their checkpoint on the report (step and
/// time from the session, fields from the accepted state); other
/// equation runs fall back to the same fields/step/time assembled
/// here. The equations solver is deterministic and carries no RNG
/// stream or pending events at this boundary, so `rng_state` is 0
/// and `pending_events` is empty either way. Non-finite final values
/// are rejected rather than written as an unreadable checkpoint.
fn write_checkpoint(
    path: &Path,
    config: &lower::Config,
    outcome: &simulate::Outcome,
) -> Result<(), String> {
    if !matches!(config, lower::Config::Equations(_)) {
        return Err(
            "--checkpoint-out only supports equation programs; this module lowers to an unsupported run kind"
                .to_owned(),
        );
    }
    let report = outcome.equations.as_ref().ok_or_else(|| {
        "--checkpoint-out: the equation run produced no final field values".to_owned()
    })?;
    let fields = report.checkpoint_fields().to_vec();
    if !outcome.simulated_seconds.is_finite()
        || fields
            .iter()
            .flat_map(|(_, values)| values.iter())
            .any(|value| !value.is_finite())
    {
        return Err(
            "--checkpoint-out: non-finite final values cannot be written as a checkpoint"
                .to_owned(),
        );
    }
    let checkpoint = match report.session_checkpoint() {
        Some(checkpoint) => checkpoint.clone(),
        None => physis_runtime::Checkpoint::new(
            "physis-equations",
            outcome.steps as u64,
            outcome.simulated_seconds,
            fields,
            0,
            Vec::new(),
        ),
    };
    fs::write(path, format!("{}\n", checkpoint.to_json()))
        .map_err(|error| format!("cannot write checkpoint {}: {error}", path.display()))
}

fn completions(shell: Shell) -> u8 {
    let mut command = Cli::command();
    generate(shell, &mut command, "physis", &mut std::io::stdout());
    0
}

struct RunOptions<'a> {
    scene: Option<&'a str>,
    csv: Option<PathBuf>,
    field: Option<&'a str>,
    steps: Option<u32>,
    json: bool,
    backend: BackendRequest,
    grid: Option<usize>,
    region_mesh: Option<&'a Path>,
    tiles: Option<Vec<usize>>,
    amr_max_level: Option<u8>,
    upscale: Option<usize>,
    zoom_threshold: Option<f64>,
    zoom_runtime: bool,
    mpm: bool,
    spatial: Option<&'static str>,
    spatial_engine: simulate::SpatialEngine,
    checkpoint_out: Option<PathBuf>,
    export: export::ExportOptions,
}

enum Program {
    Experiment(physis_physir::check::experiment::Plan),
    Solver(Box<lower::Config>),
    Blocks(Box<physis_blocks::language::Module>),
}

fn has_blocks(items: &[physis_syntax::Item]) -> bool {
    let is_block = |item| matches!(item, &physis_syntax::Item::Block(_));
    items.iter().any(is_block)
}

fn checked_config(
    path: &Path,
    grid: Option<usize>,
    mpm: bool,
    region_mesh: Option<&Path>,
) -> Result<Program, u8> {
    let source = read_source(path)?;
    let items = match parse(&source) {
        Ok(items) => items,
        Err(errors) => {
            eprint!("{}", render_diagnostics(path, &source, &errors));
            return Err(1);
        }
    };

    let (rendered, failed) = render_check_diagnostics(path, &source, &check_items(&items));
    eprint!("{rendered}");
    if failed {
        return Err(1);
    }

    if mpm && !lower::has_soft_body(&items) {
        let found = items.iter().find_map(|item| match item {
            physis_syntax::Item::Body(body) => {
                Some(format!("body `{}` is a `{}`", body.name, body.ty.name))
            }
            _ => None,
        });
        match found {
            Some(description) => {
                eprintln!("error: --mpm only applies to a `SoftBody` declaration; {description}")
            }
            None => eprintln!("error: --mpm requires a `SoftBody` declaration"),
        }
        return Err(2);
    }

    if has_blocks(&items) {
        return blocks::checked(path, &source).map(|module| Program::Blocks(Box::new(module)));
    }

    if let [physis_syntax::Item::Experiment(model)] = items.as_slice() {
        if region_mesh.is_some() {
            eprintln!("error: --region-mesh requires a compiled 3D equation system");
            return Err(2);
        }
        let mut plan = physis_physir::check::experiment::compile(model).map_err(|_| 1u8)?;
        if let Some(n) = grid {
            plan.override_count("grid", n).map_err(|e| {
                eprintln!("error: {e}");
                2u8
            })?;
        }
        return Ok(Program::Experiment(plan));
    }
    let mut config = lower::lower_with_grid(&items, grid).map_err(|error| {
        if let Some(span) = error.span {
            let (line, col) = line_column(&source, span.start);
            eprintln!("{}:{line}:{col}: error: {error}", path.display());
        } else {
            eprintln!("error: {error}");
        }
        2u8
    })?;
    if let Some(mesh) = region_mesh {
        config = region::restrict(config, mesh).map_err(|e| {
            eprintln!("error: --region-mesh {}: {e}", mesh.display());
            2u8
        })?;
    }
    Ok(Program::Solver(Box::new(config)))
}

fn compile(path: &Path, grid: Option<usize>, region_mesh: Option<&Path>, explain: bool) -> u8 {
    let config = match checked_config(path, grid, false, region_mesh) {
        Ok(Program::Experiment(plan)) => {
            print!("{plan}");
            if explain {
                for line in study::explain_lines(&study::parse_items_lenient(path), None) {
                    println!("{line}");
                }
            }
            return 0;
        }
        Ok(Program::Blocks(module)) => {
            if grid.is_some() || region_mesh.is_some() {
                eprintln!("error: building blocks have no --grid or --region-mesh");
                return 2;
            }
            return blocks::compile(&module);
        }
        Ok(Program::Solver(config)) => *config,
        Err(status) => return status,
    };
    let explanation = if explain {
        let equations = match &config {
            lower::Config::Equations(config) => Some(config.as_ref()),
            _ => None,
        };
        study::explain_lines(&study::parse_items_lenient(path), equations)
    } else {
        Vec::new()
    };
    match &config {
        lower::Config::Equations(config) => print!("{}", config.program),
        _ => {
            println!("solver: {}", config_kind(&config));
            for note in config.notes() {
                println!("note: {note}");
            }
        }
    }
    for line in &explanation {
        println!("{line}");
    }
    0
}

fn run(path: &Path, options: RunOptions<'_>) -> u8 {
    let mut config = match checked_config(path, options.grid, options.mpm, options.region_mesh) {
        Ok(Program::Experiment(plan)) => {
            if options.checkpoint_out.is_some() {
                eprintln!(
                    "error: --checkpoint-out only supports equation programs; \
                     this module is an experiment"
                );
                return 2;
            }
            if options.scene.is_some() {
                eprintln!("error: --scene requires a module with scenes");
                return 2;
            }
            return experiments::run_module(path, plan, options);
        }
        Ok(Program::Blocks(module)) => return blocks::run(&module, &options),
        Ok(Program::Solver(config)) => *config,
        Err(status) => return status,
    };
    if options.scene.is_some() {
        eprintln!("error: --scene requires a module with scenes");
        return 2;
    }
    if options.csv.is_some() {
        eprintln!("error: --csv requires an experiment module");
        return 2;
    }
    let RunOptions {
        scene: _,
        csv: _,
        field,
        steps,
        json,
        backend,
        grid: _,
        region_mesh: _,
        tiles,
        amr_max_level,
        upscale,
        zoom_threshold,
        zoom_runtime,
        mpm: _,
        spatial,
        spatial_engine,
        checkpoint_out,
        export,
    } = options;
    let started = Instant::now();
    if checkpoint_out.is_some() && !matches!(config, lower::Config::Equations(_)) {
        eprintln!(
            "error: --checkpoint-out only supports equation programs; this module lowers to {}",
            config_kind(&config)
        );
        return 2;
    }
    if let Some(name) = field {
        let lower::Config::Equations(config) = &mut config else {
            eprintln!("error: --field requires a compiled scalar equation system");
            return 2;
        };
        let Some(index) = physis_runtime::equations::output_index(&config.program, name) else {
            eprintln!("error: unknown scalar field '{name}'");
            return 2;
        };
        config.output = index;
    }

    if let Some(selector) = spatial
        && !matches!(config, lower::Config::ReactionSpatial3D(_))
    {
        eprintln!(
            "error: {selector} only supports the 3D spatial reaction solver; this module lowers to {}",
            config_kind(&config)
        );
        return 2;
    }

    if let Err(error) = validate_export(&config, &export) {
        eprintln!("error: {error}");
        return 2;
    }
    if export.requested() && (tiles.is_some() || amr_max_level.is_some()) {
        eprintln!("error: export flags are not supported with --tiles or --amr");
        return 2;
    }
    if upscale.is_some() && export.requested() {
        eprintln!("error: export flags are not supported with --upscale");
        return 2;
    }
    for note in config.notes() {
        eprintln!("note: {note}");
    }
    if let Some(ratio) = upscale {
        if zoom_runtime {
            return run_zoom_runtime(&config, ratio, zoom_threshold, steps, json, backend);
        }
        if steps.is_some() {
            eprintln!(
                "note: --steps is ignored by steady --upscale; pass --zoom-runtime to run \
                 unsteady steps"
            );
        }
        return run_upscale(&config, ratio, zoom_threshold, json, backend);
    }
    if steps.is_some() && matches!(config, lower::Config::Population(_)) {
        eprintln!(
            "note: --steps is ignored by stochastic population runs; the run simulates all \
             declared replicates over the declared horizon"
        );
    }
    if let Some(tiles) = tiles.as_deref() {
        return run_tiled(&config, tiles, steps, json, backend, started);
    }
    if let Some(max_level) = amr_max_level {
        return run_amr(&config, max_level, steps, json, backend, started);
    }

    // The GPU backend implements the thermal, coupled thermal–flow,
    // reaction-diffusion and 3D conduction thermal steps. A reaction or 3D
    // thermal run whose grid is below the device threshold stays on the host
    // and says why, without requiring an adapter.
    #[cfg(feature = "surrogate")]
    let surrogate_resolution = simulate::resolve_surrogate(&config, steps);
    #[cfg(feature = "surrogate")]
    let surrogate_run = matches!(surrogate_resolution, simulate::SurrogateResolution::Run);
    #[cfg(not(feature = "surrogate"))]
    let surrogate_run = false;
    // Preflight only kernels the selected grid will dispatch. An unsupported
    // projection must follow the same auto/explicit policy as device acquisition.
    let acquire = || {
        let device = physis_gpu::Device::new()?;
        match &config {
            lower::Config::Flow(flow) if gpu::device_projection_wins(&flow.grid) => {
                physis_gpu::PressureProjection::check_limits(&device)?
            }
            lower::Config::Flow3D(flow) if gpu::coupled3d_uses_device(flow) => {
                physis_gpu::PressureProjection3D::check_limits(&device)?
            }
            _ => {}
        }
        Ok(device)
    };
    let resolution = if surrogate_run {
        Resolution::Cpu { note: None }
    } else {
        match (&config, backend) {
            (lower::Config::Reaction(_), BackendRequest::Cpu) => Resolution::Cpu { note: None },
            (lower::Config::Reaction(reaction), _) => {
                if gpu::reaction_uses_device(reaction) {
                    match backend::resolve(backend, acquire) {
                        Ok(resolution) => resolution,
                        Err(message) => {
                            eprintln!("error: {message}");
                            return 3;
                        }
                    }
                } else {
                    Resolution::Cpu {
                        note: Some(gpu::reaction_note(reaction)),
                    }
                }
            }
            (lower::Config::ReactionSpatial3D(_), BackendRequest::Cpu) => {
                Resolution::Cpu { note: None }
            }
            (lower::Config::ReactionSpatial3D(spatial), _) => {
                if gpu::spatial3d_uses_device(spatial, spatial_engine) {
                    match backend::resolve(backend, physis_gpu::Device::new) {
                        Ok(resolution) => resolution,
                        Err(message) => {
                            eprintln!("error: {message}");
                            return 3;
                        }
                    }
                } else {
                    Resolution::Cpu {
                        note: Some(gpu::spatial3d_note(spatial, spatial_engine)),
                    }
                }
            }
            (lower::Config::Thermal3D(_), BackendRequest::Cpu) => Resolution::Cpu { note: None },
            (lower::Config::Thermal3D(thermal), _) => {
                if gpu::thermal3d_uses_device(thermal) {
                    match backend::resolve(backend, acquire) {
                        Ok(resolution) => resolution,
                        Err(message) => {
                            eprintln!("error: {message}");
                            return 3;
                        }
                    }
                } else {
                    Resolution::Cpu {
                        note: Some(gpu::thermal3d_note(thermal)),
                    }
                }
            }
            (lower::Config::Flow3D(_), BackendRequest::Cpu) => Resolution::Cpu { note: None },
            (lower::Config::Flow3D(flow), _) => {
                if gpu::coupled3d_uses_device(flow) {
                    match backend::resolve(backend, acquire) {
                        Ok(resolution) => resolution,
                        Err(message) => {
                            eprintln!("error: {message}");
                            return 3;
                        }
                    }
                } else {
                    Resolution::Cpu {
                        note: Some(gpu::coupled3d_note(flow)),
                    }
                }
            }
            (lower::Config::Mpm(_), BackendRequest::Gpu) => {
                eprintln!(
                    "note: there is no GPU path for MPM; the soft-body solve runs on the CPU backend"
                );
                Resolution::Cpu { note: None }
            }
            (lower::Config::Mpm(_), _) => Resolution::Cpu { note: None },
            (lower::Config::Equations(config), BackendRequest::Gpu) => {
                if let Err(message) = config.program.uniform_system() {
                    eprintln!("error: {message}");
                    return 3;
                }
                match backend::resolve(backend, acquire) {
                    Ok(resolution) => resolution,
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                }
            }
            (lower::Config::Equations(_), _) => Resolution::Cpu { note: None },
            (lower::Config::Population(_), BackendRequest::Gpu) => {
                eprintln!(
                    "note: there is no GPU path for stochastic population runs; \
                     the simulation runs on the CPU backend"
                );
                Resolution::Cpu { note: None }
            }
            (lower::Config::Population(_), _) => Resolution::Cpu { note: None },
            (lower::Config::Channel(_), BackendRequest::Gpu) => {
                eprintln!(
                    "note: the open channel solve runs on the CPU backend; \
                     the momentum projection has no GPU path for it"
                );
                Resolution::Cpu { note: None }
            }
            (lower::Config::Channel(_), _) => Resolution::Cpu { note: None },
            (lower::Config::Flow(_), _) | (lower::Config::Thermal(_), _) => {
                match backend::resolve(backend, acquire) {
                    Ok(resolution) => resolution,
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                }
            }
        }
    };
    if let Resolution::Cpu { note: Some(note) } = &resolution {
        eprintln!("note: {note}");
    }

    let mut exporter = if export.requested() {
        match export::Exporter::new(path, export) {
            Ok(exporter) => Some(exporter),
            Err(error) => {
                eprintln!("error: {error}");
                return 2;
            }
        }
    } else {
        None
    };

    let export_enabled = exporter.is_some();
    let mut no_frames = simulate::NoFrames;
    let sink: &mut dyn simulate::FrameSink = match exporter.as_mut() {
        Some(exporter) => exporter,
        None => &mut no_frames,
    };
    let outcome = match (&config, &resolution) {
        (lower::Config::Equations(config), Resolution::Gpu(device)) => {
            gpu_equations::execute(config, steps, device, sink)
        }
        (lower::Config::Thermal(thermal), Resolution::Gpu(device)) => {
            gpu::execute_gpu(thermal, steps, device, sink)
        }
        (lower::Config::Flow(flow), Resolution::Gpu(device)) => {
            eprintln!("note: {}", gpu::projection_note(&flow.grid));
            gpu::execute_coupled(flow, steps, device, sink)
        }
        (lower::Config::Reaction(reaction), Resolution::Gpu(device)) => {
            eprintln!("note: {}", gpu::reaction_note(reaction));
            gpu::execute_reaction(reaction, steps, device, sink)
        }
        (lower::Config::ReactionSpatial3D(spatial), Resolution::Gpu(device)) => {
            eprintln!("note: {}", gpu::spatial3d_note(spatial, spatial_engine));
            let mut diffusion = gpu::Spatial3DDiffuser::new(device);
            let label = format!("gpu ({}) (spatial 3D)", device.info().backend).to_lowercase();
            simulate::execute_with_sink_engine_diffusion(
                &config,
                steps,
                sink,
                spatial_engine,
                Some(&mut diffusion),
                &label,
            )
        }
        (lower::Config::Thermal3D(thermal), Resolution::Gpu(device)) => {
            eprintln!("note: {}", gpu::thermal3d_note(thermal));
            gpu::execute_gpu_3d(thermal, steps, device, sink)
        }
        (lower::Config::Flow3D(flow), Resolution::Gpu(device)) => {
            eprintln!("note: {}", gpu::coupled3d_note(flow));
            gpu::execute_coupled_3d(flow, steps, device, sink)
        }
        _ if export_enabled => {
            simulate::execute_with_sink_engine(&config, steps, sink, spatial_engine)
        }
        _ => simulate::execute_with_engine(&config, steps, spatial_engine),
    };
    let mut outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    #[cfg(feature = "surrogate")]
    if outcome.surrogate.is_none()
        && let simulate::SurrogateResolution::Fallback(reason) = &surrogate_resolution
    {
        let target = match &config {
            lower::Config::Thermal(thermal) => thermal
                .surrogate
                .as_ref()
                .map(|clause| clause.target.clone())
                .unwrap_or_default(),
            lower::Config::Thermal3D(thermal) => thermal
                .surrogate
                .as_ref()
                .map(|clause| clause.target.clone())
                .unwrap_or_default(),
            lower::Config::Flow3D(flow) => flow
                .surrogate
                .as_ref()
                .map(|clause| clause.target.clone())
                .unwrap_or_default(),
            _ => String::new(),
        };
        outcome.surrogate = Some(simulate::SurrogateOutcome {
            target,
            ran: false,
            #[cfg(feature = "surrogate")]
            regime: None,
            agreement: None,
            fallback: Some(reason.clone()),
            audit: None,
        });
    }
    if let Some(note) = outcome
        .surrogate
        .as_ref()
        .and_then(|surrogate| surrogate.fallback.as_ref())
    {
        eprintln!("note: {note}");
    }
    outcome.elapsed = started.elapsed();

    if let Some(exporter) = exporter.as_mut() {
        match exporter.finish(outcome.field.as_ref(), outcome.simulated_seconds) {
            Ok(files) => {
                for (path, bytes) in files {
                    eprintln!("export: {} ({bytes} bytes)", path.display());
                }
            }
            Err(error) => {
                eprintln!("error: {error}");
                return 2;
            }
        }
    }

    if let Some(checkpoint_path) = &checkpoint_out {
        if let Err(error) = write_checkpoint(checkpoint_path, &config, &outcome) {
            eprintln!("error: {error}");
            return 2;
        }
        eprintln!("checkpoint: {}", checkpoint_path.display());
    }

    if json {
        print!("{}", simulate::to_json(&outcome, &config));
    } else {
        println!(
            "{}",
            simulate::Report {
                outcome: &outcome,
                config: &config,
            }
        );
    }
    0
}

fn validate_export(config: &lower::Config, options: &export::ExportOptions) -> Result<(), String> {
    if options.png_size.is_some() && options.png.is_none() {
        return Err("--png-size requires --png".to_owned());
    }
    if options.pvd_every.is_some() && options.pvd.is_none() {
        return Err("--pvd-every requires --pvd".to_owned());
    }
    if options.pvd_every == Some(0) {
        return Err("--pvd-every needs a positive step count".to_owned());
    }
    if !options.requested() {
        return Ok(());
    }
    if matches!(config, lower::Config::Channel(_)) {
        return Err("an open channel momentum run has no scalar field to export".to_owned());
    }
    let is_3d = match config {
        lower::Config::Thermal(_) | lower::Config::Flow(_) | lower::Config::Reaction(_) => false,
        lower::Config::Equations(c) => c.program.grid().dim == 3,
        lower::Config::Channel(_) => false,
        lower::Config::Thermal3D(_)
        | lower::Config::Flow3D(_)
        | lower::Config::ReactionSpatial3D(_) => true,
        lower::Config::Mpm(_) => {
            return Err("MPM particle runs have no lattice field to export".to_owned());
        }
        lower::Config::Population(_) => {
            return Err("population runs have no lattice field to export".to_owned());
        }
    };
    if is_3d && options.png.is_some() {
        return Err("--png needs a 2D field; this run lowers to a 3D field".to_owned());
    }
    Ok(())
}

fn parse_pixel_size(text: &str) -> Result<(u32, u32), String> {
    let (width, height) = text
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("--png-size expects WxH, got `{text}`"))?;
    let width = width
        .parse::<u32>()
        .map_err(|_| format!("--png-size width is not a number in `{text}`"))?;
    let height = height
        .parse::<u32>()
        .map_err(|_| format!("--png-size height is not a number in `{text}`"))?;
    if width == 0 || height == 0 {
        return Err(format!("--png-size needs positive sides, got `{text}`"));
    }
    Ok((width, height))
}

/// Runs a lowered configuration on the tiled brick decomposition.
///
/// The tiled path carries the 2D and 3D conduction thermal models; every other
/// lowering (coupled flow, reaction) is rejected with exit code 2 instead of
/// being silently stepped on the dense grid.
fn run_tiled(
    config: &lower::Config,
    tiles: &[usize],
    steps: Option<u32>,
    json: bool,
    backend: BackendRequest,
    started: Instant,
) -> u8 {
    match config {
        lower::Config::Thermal(thermal) => {
            let bricks = match tiles {
                [bx, by] => [*bx, *by],
                _ => {
                    eprintln!("error: --tiles takes two brick counts, BX and BY");
                    return 2;
                }
            };
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --tiles runs the tiled FVM reference; the declared surrogate is not used"
                );
            }
            if backend == BackendRequest::Gpu {
                let device = match backend::resolve(BackendRequest::Gpu, physis_gpu::Device::new) {
                    Ok(Resolution::Gpu(device)) => device,
                    Ok(Resolution::Cpu { .. }) => {
                        unreachable!("an explicit GPU request cannot resolve to the CPU")
                    }
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                };
                eprintln!(
                    "note: the 2D tiled conduction schedule steps on the device \
                     (device-side halo gather, every brick advancing together); \
                     brick-level sleeping stays on the CPU tiled path"
                );
                let mut outcome = match gpu::execute_tiled(thermal, bricks, steps, &device) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        eprintln!("error: {error}");
                        return 2;
                    }
                };
                outcome.elapsed = started.elapsed();
                if json {
                    print!("{}", simulate::tiled_gpu_to_json(&outcome, thermal));
                } else {
                    println!(
                        "{}",
                        simulate::TiledGpuReport {
                            outcome: &outcome,
                            config: thermal,
                        }
                    );
                }
                return 0;
            }
            let mut outcome = match simulate::execute_tiled(thermal, bricks, steps) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            outcome.elapsed = started.elapsed();
            if json {
                print!("{}", simulate::tiled_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    simulate::TiledReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        lower::Config::Thermal3D(thermal) => {
            let bricks = match tiles {
                [bx, by, bz] => [*bx, *by, *bz],
                _ => {
                    eprintln!("error: --tiles takes three brick counts, BX, BY and BZ, for 3D");
                    return 2;
                }
            };
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --tiles runs the tiled FVM reference; the declared surrogate is not used"
                );
            }
            if backend == BackendRequest::Gpu {
                let device = match backend::resolve(BackendRequest::Gpu, physis_gpu::Device::new) {
                    Ok(Resolution::Gpu(device)) => device,
                    Ok(Resolution::Cpu { .. }) => {
                        unreachable!("an explicit GPU request cannot resolve to the CPU")
                    }
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                };
                eprintln!(
                    "note: the 3D tiled conduction schedule steps on the device \
                     (device-side halo gather, every brick advancing together); \
                     brick-level sleeping stays on the CPU tiled path"
                );
                let mut outcome = match gpu::execute_tiled3d(thermal, bricks, steps, &device) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        eprintln!("error: {error}");
                        return 2;
                    }
                };
                outcome.elapsed = started.elapsed();
                if json {
                    print!("{}", simulate::tiled3d_gpu_to_json(&outcome, thermal));
                } else {
                    println!(
                        "{}",
                        simulate::Tiled3dGpuReport {
                            outcome: &outcome,
                            config: thermal,
                        }
                    );
                }
                return 0;
            }
            let mut outcome = match simulate::execute_tiled3d(thermal, bricks, steps) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            outcome.elapsed = started.elapsed();
            if json {
                print!("{}", simulate::tiled3d_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    simulate::Tiled3dReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        other => {
            eprintln!(
                "error: --tiles only supports the 2D and 3D conduction thermal paths; \
                 this module lowers to {}",
                config_kind(other)
            );
            2
        }
    }
}

/// Runs a lowered configuration with adaptive brick refinement.
///
/// Like `--tiles`, the adaptive driver carries the 2D and 3D conduction
/// thermal models; every other lowering (coupled flow, reaction) is rejected
/// with exit code 2 instead of being silently stepped on the dense grid. A 2D
/// or 3D run with `--backend gpu` steps its bricks on the device while the
/// split and merge decisions stay on the host.
fn run_amr(
    config: &lower::Config,
    max_level: u8,
    steps: Option<u32>,
    json: bool,
    backend: BackendRequest,
    started: Instant,
) -> u8 {
    match config {
        lower::Config::Thermal(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --amr runs the adaptive FVM reference; the declared surrogate is not used"
                );
            }
            if backend == BackendRequest::Gpu && thermal.velocity != [0.; 2] {
                eprintln!(
                    "note: adaptive heat advection uses the CPU for the boundary heat balance"
                );
            } else if backend == BackendRequest::Gpu {
                let device = match backend::resolve(BackendRequest::Gpu, physis_gpu::Device::new) {
                    Ok(Resolution::Gpu(device)) => device,
                    Ok(Resolution::Cpu { .. }) => {
                        unreachable!("an explicit GPU request cannot resolve to the CPU")
                    }
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                };
                eprintln!(
                    "note: the 2D adaptive bricks step on the device \
                     (per-level upwind sweep in double-single); split and merge \
                     decisions stay on the host"
                );
                let mut outcome = match gpu::execute_amr(thermal, max_level, steps, &device) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        eprintln!("error: {error}");
                        return 2;
                    }
                };
                outcome.elapsed = started.elapsed();
                if json {
                    print!("{}", simulate::amr_to_json(&outcome, thermal));
                } else {
                    println!(
                        "{}",
                        simulate::AmrReport {
                            outcome: &outcome,
                            config: thermal,
                        }
                    );
                }
                return 0;
            }
            let mut outcome = match simulate::execute_amr(thermal, max_level, steps) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            outcome.elapsed = started.elapsed();
            if json {
                print!("{}", simulate::amr_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    simulate::AmrReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        lower::Config::Thermal3D(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --amr runs the adaptive FVM reference; the declared surrogate is not used"
                );
            }
            if backend == BackendRequest::Gpu {
                let device = match backend::resolve(BackendRequest::Gpu, physis_gpu::Device::new) {
                    Ok(Resolution::Gpu(device)) => device,
                    Ok(Resolution::Cpu { .. }) => {
                        unreachable!("an explicit GPU request cannot resolve to the CPU")
                    }
                    Err(message) => {
                        eprintln!("error: {message}");
                        return 3;
                    }
                };
                eprintln!(
                    "note: the 3D adaptive bricks step on the device \
                     (per-level upwind sweep in double-single); split and merge \
                     decisions stay on the host"
                );
                let mut outcome = match gpu::execute_amr3d(thermal, max_level, steps, &device) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        eprintln!("error: {error}");
                        return 2;
                    }
                };
                outcome.elapsed = started.elapsed();
                if json {
                    print!("{}", simulate::amr3d_to_json(&outcome, thermal));
                } else {
                    println!(
                        "{}",
                        simulate::Amr3dReport {
                            outcome: &outcome,
                            config: thermal,
                        }
                    );
                }
                return 0;
            }
            let mut outcome = match simulate::execute_amr3d(thermal, max_level, steps) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            outcome.elapsed = started.elapsed();
            if json {
                print!("{}", simulate::amr3d_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    simulate::Amr3dReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        other => {
            eprintln!(
                "error: --amr only supports the 2D and 3D conduction thermal paths; \
                 this module lowers to {}",
                config_kind(other)
            );
            2
        }
    }
}

/// Runs the steady upscaled conduction comparison for a lowered 2D or 3D
/// thermal configuration: effective tensors, bounds check, optional zoom and
/// the dense fine reference error.
///
/// Only the 2D and 3D conduction thermal paths carry a conductivity field to
/// upscale; every other lowering is rejected with exit code 2.
fn run_upscale(
    config: &lower::Config,
    ratio: usize,
    zoom_threshold: Option<f64>,
    json: bool,
    backend: BackendRequest,
) -> u8 {
    if backend == BackendRequest::Gpu {
        eprintln!("note: --upscale runs on the CPU steady reference; the GPU backend is not used");
    }
    let options = upscale::UpscaleOptions {
        ratio,
        zoom_threshold,
    };
    match config {
        lower::Config::Thermal(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --upscale runs the steady FVM reference; the declared surrogate is not used"
                );
            }
            let outcome = match upscale::execute(thermal, options) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            if json {
                print!("{}", upscale::upscale_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    upscale::UpscaleReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        lower::Config::Thermal3D(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --upscale runs the steady FVM reference; the declared surrogate is not used"
                );
            }
            let outcome = match upscale::execute_3d(thermal, options) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            if json {
                print!("{}", upscale::upscale_3d_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    upscale::Upscale3DReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        other => {
            eprintln!(
                "error: --upscale only supports the 2D and 3D conduction thermal paths; \
                 this module lowers to {}",
                config_kind(other)
            );
            2
        }
    }
}

/// Runs the unsteady zoom runtime on a lowered 2D or 3D conduction thermal
/// configuration: patches spawn over `--zoom-threshold`, advance with the
/// coarse step, retire when they flatten, and both the zoomed and coarse-only
/// histories are compared with the dense fine reference.
///
/// Only the 2D and 3D conduction thermal paths carry a conductivity field to
/// upscale; every other lowering is rejected with exit code 2.
fn run_zoom_runtime(
    config: &lower::Config,
    ratio: usize,
    zoom_threshold: Option<f64>,
    steps: Option<u32>,
    json: bool,
    backend: BackendRequest,
) -> u8 {
    if backend == BackendRequest::Gpu {
        eprintln!("note: --zoom-runtime runs on the CPU; the GPU backend is not used");
    }
    let options = upscale::RuntimeOptions {
        ratio,
        zoom_threshold,
        steps,
    };
    match config {
        lower::Config::Thermal(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --zoom-runtime runs the unsteady FVM reference; \
                     the declared surrogate is not used"
                );
            }
            let outcome = match upscale::execute_runtime(thermal, options) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            if json {
                print!("{}", upscale::runtime_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    upscale::RuntimeReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        lower::Config::Thermal3D(thermal) => {
            if thermal.surrogate.is_some() {
                eprintln!(
                    "note: --zoom-runtime runs the unsteady FVM reference; \
                     the declared surrogate is not used"
                );
            }
            let outcome = match upscale::execute_runtime_3d(thermal, options) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("error: {error}");
                    return 2;
                }
            };
            if json {
                print!("{}", upscale::runtime_3d_to_json(&outcome, thermal));
            } else {
                println!(
                    "{}",
                    upscale::Runtime3DReport {
                        outcome: &outcome,
                        config: thermal,
                    }
                );
            }
            0
        }
        other => {
            eprintln!(
                "error: --zoom-runtime only supports the 2D and 3D conduction thermal paths; \
                 this module lowers to {}",
                config_kind(other)
            );
            2
        }
    }
}

fn config_kind(config: &lower::Config) -> &'static str {
    match config {
        lower::Config::Thermal(_) => "the 2D conduction thermal path",
        lower::Config::Thermal3D(_) => "a 3D thermal run",
        lower::Config::Flow(_) => "a 2D coupled thermal–flow run",
        lower::Config::Flow3D(_) => "a 3D coupled thermal–flow run",
        lower::Config::Equations(_) => "a compiled scalar equation system",
        lower::Config::Channel(_) => "an open channel momentum run",
        lower::Config::Reaction(_) => "a reaction–diffusion run",
        lower::Config::ReactionSpatial3D(_) => "a 3D spatial reaction run",
        lower::Config::Mpm(_) => "an MPM soft-body run",
        lower::Config::Population(_) => "a stochastic population run",
    }
}

fn check(path: &Path, json: bool) -> u8 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(status) => return status,
    };
    match parse(&source) {
        Ok(items) => {
            let diagnostics = diagnose(&items);
            // Blocks are checked by building them, once they are in order.
            if diagnostics.is_empty() && has_blocks(&items) {
                let problems = blocks::problems(path, &source);
                let ok = problems.is_empty();
                if json {
                    let entries: Vec<String> = problems.iter().map(blocks::problem_json).collect();
                    println!(
                        "{{\"ok\":{ok},\"items\":{},\"diagnostics\":[{}]}}",
                        items.len(),
                        entries.join(",")
                    );
                } else if ok {
                    println!("ok: {} items", items.len());
                }
                if !json {
                    blocks::report(&problems);
                }
                return u8::from(!ok);
            }
            if json {
                let failed = diagnostics
                    .iter()
                    .any(|found| found.diagnostic.severity == Severity::Error);
                print!(
                    "{}",
                    render_check_json(path, &source, items.len(), &diagnostics)
                );
                return u8::from(failed);
            }
            if diagnostics.is_empty() {
                println!("ok: {} items", items.len());
                return 0;
            }
            let plain: Vec<Diagnostic> = diagnostics
                .into_iter()
                .map(|found| found.diagnostic)
                .collect();
            let (rendered, failed) = render_check_diagnostics(path, &source, &plain);
            eprint!("{rendered}");
            u8::from(failed)
        }
        Err(errors) => {
            if json {
                print!("{}", render_parse_json(path, &source, &errors));
            } else {
                eprint!("{}", render_diagnostics(path, &source, &errors));
            }
            1
        }
    }
}

fn render_check_json(
    path: &Path,
    source: &str,
    items: usize,
    diagnostics: &[CheckDiagnostic],
) -> String {
    let failed = diagnostics
        .iter()
        .any(|found| found.diagnostic.severity == Severity::Error);
    let mut out = format!("{{\"ok\":{},\"items\":{items},\"diagnostics\":[", !failed);
    for (index, found) in diagnostics.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let (line, column) = line_column(source, found.diagnostic.span.start);
        let severity = match found.diagnostic.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        let prefix = format!("{}: ", found.declaration);
        let message = found
            .diagnostic
            .message
            .strip_prefix(&prefix)
            .unwrap_or(&found.diagnostic.message);
        out.push_str(&format!(
            "{{\"severity\":{},\"file\":{},\"line\":{line},\"column\":{column},\"message\":{},\"declaration\":{}}}",
            json_string(severity),
            json_string(&path.display().to_string()),
            json_string(message),
            json_string(&found.declaration),
        ));
    }
    out.push_str("]}\n");
    out
}

fn render_parse_json(path: &Path, source: &str, errors: &[ParseError]) -> String {
    let mut out = "{\"ok\":false,\"items\":0,\"diagnostics\":[".to_string();
    for (index, error) in errors.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let (line, column) = line_column(source, error.span.start);
        out.push_str(&format!(
            "{{\"severity\":\"error\",\"file\":{},\"line\":{line},\"column\":{column},\"message\":{},\"declaration\":null}}",
            json_string(&path.display().to_string()),
            json_string(&error.message),
        ));
    }
    out.push_str("]}\n");
    out
}

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn fmt(path: &Path, check: bool) -> u8 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(status) => return status,
    };
    match parse(&source) {
        Ok(items) => {
            let formatted = format(&items);
            if !check {
                print!("{formatted}");
                return 0;
            }
            if formatted == source {
                0
            } else {
                eprintln!("physis: {}: not canonically formatted", path.display());
                1
            }
        }
        Err(errors) => {
            eprint!("{}", render_diagnostics(path, &source, &errors));
            1
        }
    }
}

fn read_source(path: &Path) -> Result<String, u8> {
    fs::read_to_string(path).map_err(|error| {
        eprintln!("physis: {}: {error}", path.display());
        2
    })
}

fn render_check_diagnostics(
    path: &Path,
    source: &str,
    diagnostics: &[Diagnostic],
) -> (String, bool) {
    let mut rendered = String::new();
    let mut failed = false;
    for diagnostic in diagnostics {
        let severity = match diagnostic.severity {
            Severity::Error => {
                failed = true;
                "error"
            }
            Severity::Warning => "warning",
        };
        let (line, column) = line_column(source, diagnostic.span.start);
        rendered.push_str(&format!(
            "{}:{line}:{column}: {severity}: {}\n",
            path.display(),
            diagnostic.message
        ));
    }
    (rendered, failed)
}

fn render_diagnostics(path: &Path, source: &str, errors: &[ParseError]) -> String {
    let mut rendered = String::new();
    for error in errors {
        let (line, column) = line_column(source, error.span.start);
        rendered.push_str(&format!(
            "{}:{line}:{column}: error: {}\n",
            path.display(),
            error.message
        ));
    }
    rendered
}

fn line_column(source: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(source.len());
    let mut line = 1;
    let mut column = 1;
    for (index, ch) in source.char_indices() {
        if index >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}
