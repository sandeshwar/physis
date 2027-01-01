//! Modules of building blocks: `import`, `object` and `scene`.

use std::path::Path;
use std::time::Instant;

use physis_blocks::language::{Module, Problem, explain};
use physis_blocks::{Failure, Library, Load, Origin, Scene, Treatment};

use crate::RunOptions;
use crate::backend::BackendRequest;
use crate::json_string;
use crate::upscale::json_number;

/// Read a module and its imports. Building is left to the caller.
fn load(path: &Path, source: &str) -> Result<Module, Vec<Problem>> {
    let library = Library::builtin().map_err(|error| {
        vec![Problem {
            path: path.to_path_buf(),
            line: 1,
            column: 1,
            declaration: None,
            message: error.to_string(),
        }]
    })?;
    Module::new(path, source, library)
}

/// Everything that is wrong with a module, in its own file or an imported one.
pub fn problems(path: &Path, source: &str) -> Vec<Problem> {
    match load(path, source) {
        Ok(module) => module.check(),
        Err(problems) => problems,
    }
}

/// Read a module that has no problems.
pub fn checked(path: &Path, source: &str) -> Result<Module, u8> {
    let module = load(path, source);
    let found = match &module {
        Ok(module) => module.check(),
        Err(problems) => problems.clone(),
    };
    report(&found);
    match module {
        Ok(module) if found.is_empty() => Ok(module),
        _ => Err(1),
    }
}

pub fn report(problems: &[Problem]) {
    for problem in problems {
        eprintln!("{problem}");
    }
}

/// One entry of `physis check --json`.
pub fn problem_json(problem: &Problem) -> String {
    let declaration = problem.declaration.as_deref();
    format!(
        "{{\"severity\":\"error\",\"file\":{},\"line\":{},\"column\":{},\"message\":{},\"declaration\":{}}}",
        json_string(&problem.path.display().to_string()),
        problem.line,
        problem.column,
        json_string(&problem.message),
        declaration.map_or("null".to_string(), json_string),
    )
}

fn failed(problem: &Problem) -> u8 {
    eprintln!("{problem}");
    1
}

/// Print what the objects and scenes of a module are.
pub fn compile(module: &Module) -> u8 {
    for name in module.objects() {
        let object = match module.object(name) {
            Ok(object) => object,
            Err(problem) => return failed(&problem),
        };
        let [x, y, z] = object.balance_point();
        println!(
            "object {name}: {:.4} kg, balance point ({x:.4}, {y:.4}, {z:.4}) m",
            object.mass()
        );
        for (piece, of) in object.pieces() {
            println!("  {piece}: {:.4} kg of {}", of.mass(), of.material().id);
        }
    }
    for name in module.scenes() {
        let run = match module.scene(name) {
            Ok(run) => run,
            Err(problem) => return failed(&problem),
        };
        let objects: Vec<&str> = (0..run.scene.count())
            .map(|index| run.scene.object(index).name())
            .collect();
        println!("scene {name}: {} s, {}", run.duration, objects.join(", "));
    }
    0
}

/// The scene to run: the one that is named, or the only one.
fn choose<'a>(module: &'a Module, wanted: Option<&str>) -> Result<&'a str, String> {
    let names: Vec<&str> = module.scenes().collect();
    match (wanted, &names[..]) {
        (_, []) => Err("this module has no scene to run".to_string()),
        (None, [only]) => Ok(only),
        (None, _) => Err(format!("choose a scene with --scene: {}", names.join(", "))),
        (Some(wanted), _) => (names.iter().find(|name| **name == wanted).copied())
            .ok_or_else(|| format!("there is no scene {wanted}, only: {}", names.join(", "))),
    }
}

/// Run one scene and print its report.
pub fn run(module: &Module, options: &RunOptions<'_>) -> u8 {
    if let Some(flag) = unsupported(options) {
        eprintln!("error: {flag} does not apply to a scene, which supports --scene and --json");
        return 2;
    }
    if options.backend == BackendRequest::Gpu {
        eprintln!("error: scenes run on the CPU only");
        return 3;
    }
    let name = match choose(module, options.scene) {
        Ok(name) => name,
        Err(message) => {
            eprintln!("error: {message}");
            return 2;
        }
    };
    let started = Instant::now();
    let mut run = match module.scene(name) {
        Ok(run) => run,
        Err(problem) => return failed(&problem),
    };
    if let Err(error) = run.scene.advance(run.duration) {
        eprintln!(
            "error: {name} stopped after {:.3} s: {}",
            run.scene.time(),
            explain(&error)
        );
        return 2;
    }
    if options.json {
        println!(
            "{}",
            json(name, &run.scene, started.elapsed().as_secs_f64())
        );
    } else {
        print_run(name, &run.scene);
    }
    0
}

/// The first given option that means nothing for a scene.
fn unsupported(options: &RunOptions<'_>) -> Option<&'static str> {
    let export = &options.export;
    [
        ("--steps", options.steps.is_some()),
        ("--grid", options.grid.is_some()),
        ("--region-mesh", options.region_mesh.is_some()),
        ("--tiles", options.tiles.is_some()),
        ("--amr", options.amr_max_level.is_some()),
        ("--upscale", options.upscale.is_some()),
        ("--spatial", options.spatial.is_some()),
        ("--field", options.field.is_some()),
        ("--csv", options.csv.is_some()),
        ("--checkpoint-out", options.checkpoint_out.is_some()),
        ("--vti", export.vti.is_some()),
        ("--png", export.png.is_some()),
        ("--png-size", export.png_size.is_some()),
        ("--pvd", export.pvd.is_some()),
        ("--pvd-every", export.pvd_every.is_some()),
    ]
    .into_iter()
    .find_map(|(flag, given)| given.then_some(flag))
}

fn print_run(name: &str, scene: &Scene) {
    println!("scene {name} after {:.3} s:", scene.time());
    for index in 0..scene.count() {
        let state = scene.state_of(index);
        let [x, y, z] = state.position;
        let speed = state.velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!(
            "  {}: {:.4} kg at ({x:.3}, {y:.3}, {z:.3}) m, {speed:.3} m/s, {:.2} K",
            scene.object(index).name(),
            scene.object(index).mass(),
            state.temperature_k
        );
    }
    print!("{}", scene.report());
}

fn list<T>(items: impl IntoIterator<Item = T>, write: impl Fn(T) -> String) -> String {
    let items: Vec<String> = items.into_iter().map(write).collect();
    format!("[{}]", items.join(","))
}

/// `{"key":value,...}`; the values are JSON already.
fn object(fields: &[(&str, String)]) -> String {
    let fields: Vec<String> = fields
        .iter()
        .map(|(key, value)| format!("{}:{value}", json_string(key)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

fn json(name: &str, scene: &Scene, elapsed: f64) -> String {
    let number = json_number;
    let numbers = |values: &[f64]| list(values.iter().copied(), json_number);
    let names = |values: &[String]| list(values, |name| json_string(name));
    let maybe = |value: Option<f64>| value.map_or("null".to_string(), json_number);
    let load_fields = |load: &Load| {
        let failure = match load.failure {
            Failure::Breaks => "breaks",
            Failure::Bends => "bends",
            Failure::Crushes => "crushes",
        };
        vec![
            ("of", json_string(&load.of)),
            ("failure", json_string(failure)),
            ("share", number(load.share)),
            ("share_range", numbers(&load.range)),
            ("time", number(load.time)),
            ("crack_energy_share", number(load.cracked)),
        ]
    };
    let report = scene.report();
    let energy = &report.energy;
    object(&[
        ("scene", json_string(name)),
        ("backend", json_string("cpu")),
        ("simulated_seconds", number(scene.time())),
        ("elapsed_seconds", number(elapsed)),
        ("at_rest", scene.is_at_rest().to_string()),
        (
            "objects",
            list(0..scene.count(), |index| {
                let state = scene.state_of(index);
                object(&[
                    ("name", json_string(scene.object(index).name())),
                    ("mass", number(scene.object(index).mass())),
                    ("position", numbers(&state.position)),
                    ("velocity", numbers(&state.velocity)),
                    ("spin", numbers(&state.spin)),
                    ("orientation", numbers(&state.orientation)),
                    ("temperature", number(state.temperature_k)),
                ])
            }),
        ),
        (
            "energy",
            object(&[
                ("start", number(energy.start)),
                ("kinetic", number(energy.kinetic)),
                ("potential", number(energy.potential)),
                ("lost_in_hits", number(energy.lost_in_hits)),
                ("lost_in_contact", number(energy.lost_in_contact)),
                ("lost_in_breaks", number(energy.lost_in_breaks)),
                ("lost_in_bends", number(energy.lost_in_bends)),
                ("lost_to_air", number(energy.lost_to_air)),
                ("unexplained_motion", number(energy.unexplained_motion())),
                ("heat_to_air", number(energy.heat_to_air)),
                ("heat_stored", number(energy.heat_stored)),
                ("unexplained_heat", number(energy.unexplained_heat())),
            ]),
        ),
        (
            "hits",
            list(&report.hits, |hit| {
                object(&[
                    ("time", number(hit.time)),
                    ("between", names(&hit.between)),
                    ("position", numbers(&hit.position)),
                    ("speed", number(hit.speed)),
                    ("restitution", number(hit.restitution)),
                    ("impulse", number(hit.impulse)),
                    ("force", maybe(hit.force)),
                    ("duration", maybe(hit.duration)),
                    ("dented", hit.dented.to_string()),
                    ("dent", maybe(hit.dent)),
                    ("energy_lost", number(hit.energy_lost)),
                ])
            }),
        ),
        (
            "breaks",
            list(&report.breaks, |broken| {
                let null = || "null".to_string();
                let mut fields = load_fields(&broken.load);
                fields.extend([
                    ("at", broken.at.map_or_else(null, |at| numbers(&at))),
                    (
                        "hit",
                        broken.hit.as_ref().map_or_else(null, |hit| names(hit)),
                    ),
                    ("into", names(&broken.into)),
                    ("energy_lost", number(broken.energy_lost)),
                    ("crack_energy", maybe(broken.crack_energy)),
                ]);
                object(&fields)
            }),
        ),
        (
            "bends",
            list(&report.bends, |bend| {
                let null = || "null".to_string();
                let mut fields = load_fields(&bend.load);
                fields.extend([
                    ("at", bend.at.map_or_else(null, |at| numbers(&at))),
                    ("angle", number(bend.angle)),
                    ("hit", bend.hit.as_ref().map_or_else(null, |hit| names(hit))),
                    ("energy", number(bend.energy)),
                ]);
                object(&fields)
            }),
        ),
        (
            "loads",
            list(&report.loads, |load| object(&load_fields(load))),
        ),
        (
            "hinges",
            list(&report.hinges, |hinge| {
                object(&[
                    ("between", names(&hinge.between)),
                    ("position", numbers(&hinge.position)),
                    ("axis", numbers(&hinge.axis)),
                    ("force", number(hinge.force)),
                    ("time", number(hinge.time)),
                ])
            }),
        ),
        (
            "values",
            list(&report.values, |value| {
                let source = match &value.origin {
                    Origin::Library(source) => json_string(source),
                    Origin::Assumed => "null".to_string(),
                };
                object(&[
                    ("of", json_string(&value.of)),
                    ("name", json_string(&value.name)),
                    ("value", number(value.value)),
                    ("spread", maybe(value.spread)),
                    ("unit", json_string(&value.unit)),
                    ("assumed", (value.origin == Origin::Assumed).to_string()),
                    ("source", source),
                ])
            }),
        ),
        (
            "effects",
            list(&report.effects, |effect| {
                let (treatment, detail) = match &effect.treatment {
                    Treatment::Computed(how) => ("computed", how.clone()),
                    Treatment::Negligible {
                        estimate,
                        tolerance,
                        unit,
                    } => (
                        "negligible",
                        format!("at most {estimate:.2e}{unit} (tolerance {tolerance}{unit})"),
                    ),
                    Treatment::NotAvailable(why) => ("not_available", why.clone()),
                };
                object(&[
                    ("of", json_string(&effect.of)),
                    ("name", json_string(effect.name)),
                    ("treatment", json_string(treatment)),
                    ("detail", json_string(&detail)),
                ])
            }),
        ),
    ])
}
