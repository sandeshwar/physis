//! Study commands built on physis-validation: verify, converge,
//! uncertainty, validate, benchmark and inspect, plus the
//! --explain lines printed by compile.
//!
//! Honest scope: the run-based studies (converge, uncertainty,
//! validate) execute the model in process through the same
//! parse/check/lower path as run and the CPU equation executor, and
//! they currently support compiled equation programs only. Other
//! lowerings are rejected with exit status 2 instead of being silently
//! approximated. User errors exit with status 2 and a message on
//! stderr, following the existing CLI conventions.

use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use physis_syntax::Item;
use physis_syntax::ast::{Expr, ExprKind, SolveClause};

/// Final means of every declared field of an equation run, in
/// declaration order.
type MeanList = Vec<(String, f64)>;

/// Parses a module for explanation/count purposes without printing
/// diagnostics. Callers only use this after the checked path has
/// already succeeded (or failed and reported), so a parse failure
/// simply yields no items.
pub(crate) fn parse_items_lenient(path: &Path) -> Vec<Item> {
    match crate::read_source(path) {
        Ok(source) => physis_syntax::parse(&source).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn count_fields(items: &[Item]) -> usize {
    items
        .iter()
        .filter(|item| matches!(item, Item::Field(_)))
        .count()
}

fn count_laws(items: &[Item]) -> usize {
    items
        .iter()
        .filter(|item| matches!(item, Item::Law(_)))
        .count()
}

fn count_solve_clauses(items: &[Item]) -> usize {
    items
        .iter()
        .map(|item| match item {
            Item::Solve(solve) => solve.clauses.len(),
            _ => 0,
        })
        .sum()
}

/// Renders the declared type of a field, e.g. Scalar<K> @Cell.
fn field_type(field: &physis_syntax::ast::Field) -> String {
    let mut text = field.ty.name.clone();
    if let Some(unit) = &field.ty.unit {
        text.push_str(&format!("<{}>", unit.text));
    }
    if let Some(marker) = &field.ty.marker {
        text.push_str(&format!(" @{marker}"));
    }
    text
}

/// Short description of an expression for explanation lines: the
/// callee name for calls (fixed, local_cfl, ...), identifiers and
/// numeric literals as written, quantities as value<unit>.
fn expr_desc(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Ident(name) | ExprKind::Number(name) => name.clone(),
        ExprKind::Quantity { value, unit } => format!("{}<{}>", expr_desc(value), unit.text),
        ExprKind::Call { callee, .. } => expr_desc(callee),
        ExprKind::Unary {
            op: physis_syntax::ast::UnaryOp::Neg,
            expr: inner,
        } => format!("-{}", expr_desc(inner)),
        _ => "<expr>".to_string(),
    }
}

fn solve_clause_desc(clause: &SolveClause) -> String {
    match clause {
        SolveClause::Setting { name, value } => format!("{name}={}", expr_desc(value)),
        SolveClause::Refine { target, .. } => format!("refine {target}"),
        SolveClause::Surrogate { target, .. } => format!("surrogate {target}"),
    }
}

/// Explanation lines for compile --explain, derived from the source
/// declarations and, for a compiled equation system, from the
/// classification the compiler itself exposes (per-field operators
/// and the selected integrator).
pub(crate) fn explain_lines(
    items: &[Item],
    equations: Option<&crate::lower::EquationConfig>,
) -> Vec<String> {
    let mut lines = vec!["explain:".to_string()];
    if let Some(config) = equations {
        let program = &config.program;
        let (solver, method) = program.solver(program.integrator());
        lines.push(format!("solver: {solver} ({method})"));
        let grid = program.grid();
        let shape: Vec<String> = grid.shape[..grid.dim]
            .iter()
            .map(usize::to_string)
            .collect();
        lines.push(format!("grid: {} cells", shape.join(" x ")));
        for (index, field) in program.fields().iter().enumerate() {
            let mut operators: Vec<&str> = program.operators(index).collect();
            if operators.is_empty() {
                operators.push("none");
            }
            lines.push(format!(
                "field {}: unit {}, operators: {}",
                field.name,
                field.unit,
                operators.join(", ")
            ));
        }
    } else {
        for item in items {
            if let Item::Field(field) = item {
                lines.push(format!("field {}: type {}", field.name, field_type(field)));
            }
        }
    }
    for item in items {
        match item {
            Item::Domain(domain) => {
                lines.push(format!("domain {}: {}", domain.name, domain.ty.name));
            }
            Item::Law(law) => {
                let mut line = format!("law {}: {} statement(s)", law.name, law.body.len());
                if !law.conserves.is_empty() {
                    line.push_str(&format!(", conserves {}", law.conserves.join(", ")));
                }
                lines.push(line);
            }
            Item::Reaction(reaction) => {
                lines.push(format!(
                    "reaction {}: {} entrie(s)",
                    reaction.name,
                    reaction.entries.len()
                ));
            }
            Item::Couple(couple) => {
                lines.push(format!(
                    "couple {}: {} statement(s)",
                    couple.name,
                    couple.body.len()
                ));
            }
            Item::Solve(solve) => {
                if solve.clauses.is_empty() {
                    lines.push(format!("solve {}: (no clauses)", solve.name));
                } else {
                    let clauses: Vec<String> =
                        solve.clauses.iter().map(solve_clause_desc).collect();
                    lines.push(format!("solve {}: {}", solve.name, clauses.join(", ")));
                }
            }
            Item::Experiment(experiment) => {
                lines.push(format!(
                    "experiment {}: {} option(s)",
                    experiment.model,
                    experiment.entries.len()
                ));
            }
            _ => {}
        }
    }
    lines
}

/// Lowers a module through the checked path used by run/compile.
fn solver_config_from_path(
    path: &Path,
    grid: Option<usize>,
) -> Result<crate::lower::Config, String> {
    match crate::checked_config(path, grid, false, None) {
        Ok(crate::Program::Solver(config)) => Ok(*config),
        Ok(crate::Program::Experiment(_)) => Err(
            "only equation programs are supported here; this module is an experiment".to_string(),
        ),
        Err(_) => Err(
            "the module failed to parse, check or lower (see diagnostics on stderr)".to_string(),
        ),
    }
}

/// Runs a lowered configuration on the CPU executor and returns the
/// final mean of every declared field. Only compiled equation
/// programs carry per-field final values at this boundary; every
/// other lowering is rejected explicitly.
fn run_field_means(config: &crate::lower::Config) -> Result<MeanList, String> {
    let equations = match config {
        crate::lower::Config::Equations(config) => config,
        other => {
            return Err(format!(
                "only equation programs are supported here; this module lowers to {}",
                crate::config_kind(other)
            ));
        }
    };
    let outcome =
        crate::simulate::execute_with_engine(config, None, crate::simulate::SpatialEngine::Exact)?;
    let report = outcome
        .equations
        .as_ref()
        .ok_or_else(|| "the equation run produced no final field values".to_string())?;
    let final_fields = report.checkpoint_fields();
    let declared = equations.program.fields();
    let mask = equations.program.active_mask();
    let mut means = Vec::with_capacity(declared.len());
    for (index, field) in declared.iter().enumerate() {
        let values = if final_fields.len() == declared.len() + 1 {
            &final_fields[index + 1].1
        } else {
            &final_fields
                .iter()
                .find(|(name, _)| name == &field.name)
                .ok_or_else(|| format!("no final values for field '{}'", field.name))?
                .1
        };
        let mut sum = 0.0;
        let mut count = 0usize;
        for (cell, &value) in values.iter().enumerate() {
            if mask.is_some_and(|active| !active[cell]) {
                continue;
            }
            if !value.is_finite() {
                return Err(format!("non-finite final value in field '{}'", field.name));
            }
            sum += value;
            count += 1;
        }
        if count == 0 {
            return Err(format!("field '{}' has no active cells", field.name));
        }
        let mean = sum / count as f64;
        if !mean.is_finite() {
            return Err(format!("non-finite final mean of field '{}'", field.name));
        }
        means.push((field.name.clone(), mean));
    }
    Ok(means)
}

/// Picks the observable mean: the named field, or the first declared
/// field when no observable was given.
fn select_mean(means: &MeanList, observable: Option<&str>) -> Result<(String, f64), String> {
    match observable {
        Some(name) => means
            .iter()
            .find(|(field, _)| field == name)
            .map(|(field, mean)| (field.clone(), *mean))
            .ok_or_else(|| {
                let available: Vec<&str> = means.iter().map(|(field, _)| field.as_str()).collect();
                format!(
                    "unknown observable field '{name}'; declared fields: {}",
                    available.join(", ")
                )
            }),
        None => means
            .first()
            .cloned()
            .ok_or_else(|| "the model declares no fields".to_string()),
    }
}

/// physis verify <file>: parse + check + compile (no stepping),
/// then print declaration counts and the lowered kind.
pub(crate) fn verify(path: &Path) -> u8 {
    let program = match crate::checked_config(path, None, false, None) {
        Ok(program) => program,
        Err(status) => return status,
    };
    let items = parse_items_lenient(path);
    println!("ok: {}", path.display());
    println!("items: {}", items.len());
    println!("fields: {}", count_fields(&items));
    println!("laws: {}", count_laws(&items));
    println!("solve_clauses: {}", count_solve_clauses(&items));
    match &program {
        crate::Program::Experiment(_) => println!("kind: experiment"),
        crate::Program::Solver(config) => {
            println!("kind: {}", crate::config_kind(config));
            if let crate::lower::Config::Equations(config) = config.as_ref() {
                println!("compiled_fields: {}", config.program.fields().len());
            }
        }
    }
    0
}

fn parse_grids(argument: &str) -> Result<Vec<usize>, String> {
    if argument.trim().is_empty() {
        return Err(
            "--grids needs at least two comma-separated cell counts, e.g. 4,8,16".to_string(),
        );
    }
    let mut grids = Vec::new();
    for part in argument.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("empty grid count in --grids '{argument}'"));
        }
        let count: usize = part
            .parse()
            .map_err(|_| format!("grid count '{part}' is not a positive integer"))?;
        if count == 0 {
            return Err("grid counts must be positive".to_string());
        }
        if grids.contains(&count) {
            return Err(format!("duplicate grid count {count} in --grids"));
        }
        grids.push(count);
    }
    Ok(grids)
}

/// physis converge <file> --grids 4,8,16 [--observable field]:
/// runs the equation program at each grid override, reports the
/// final observable mean and the error proxy
/// |value(n) - value(finest)|, and fits an observed order with
/// physis-validation where at least two grids have a positive
/// error proxy (so at least three grids are needed for a fit).
pub(crate) fn converge(path: &Path, grids_arg: &str, observable: Option<&str>) -> u8 {
    let grids = match parse_grids(grids_arg) {
        Ok(grids) => grids,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    if grids.len() < 2 {
        eprintln!("error: converge needs at least two grids, e.g. --grids 4,8,16");
        return 2;
    }
    let mut rows: Vec<(usize, String, f64)> = Vec::with_capacity(grids.len());
    for &grid in &grids {
        let config = match solver_config_from_path(path, Some(grid)) {
            Ok(config) => config,
            Err(error) => {
                eprintln!("error: grid {grid}: {error}");
                return 2;
            }
        };
        let means = match run_field_means(&config) {
            Ok(means) => means,
            Err(error) => {
                eprintln!("error: grid {grid}: {error}");
                return 2;
            }
        };
        match select_mean(&means, observable) {
            Ok((name, value)) => rows.push((grid, name, value)),
            Err(error) => {
                eprintln!("error: {error}");
                return 2;
            }
        }
    }
    let finest = rows.iter().map(|(grid, _, _)| *grid).max().unwrap_or(0);
    let finest_value = rows
        .iter()
        .find(|(grid, _, _)| *grid == finest)
        .map(|(_, _, value)| *value)
        .unwrap_or(0.0);
    println!("observable: {}", rows[0].1);
    println!("grid value error_proxy");
    let mut step_sizes = Vec::new();
    let mut errors = Vec::new();
    for (grid, _, value) in &rows {
        let error = (value - finest_value).abs();
        if *grid == finest {
            println!("{grid} {value} 0 (finest)");
        } else {
            println!("{grid} {value} {error}");
            if error > 0.0 {
                step_sizes.push(1.0 / *grid as f64);
                errors.push(error);
            }
        }
    }
    if step_sizes.len() >= 2 {
        match physis_validation::convergence::fit_order(&step_sizes, &errors) {
            Ok(order) => println!("fitted_order: {order}"),
            Err(error) => {
                eprintln!("error: fitted order: {error}");
                return 2;
            }
        }
    } else {
        println!(
            "fitted_order: unavailable ({} grid(s) have a positive error proxy; at least two positive errors, from at least three grids, are needed to fit an order)",
            step_sizes.len()
        );
    }
    0
}

/// A parsed --param name=value±sigma specification.
struct ParamSpec {
    name: String,
    nominal: f64,
    sigma: f64,
}

fn parse_param_spec(argument: &str) -> Result<ParamSpec, String> {
    let hint = "expected --param NAME=VALUE±SIGMA (the ± may also be written +/-), e.g. --param displacement=1±0.01";
    let (name, rest) = argument.split_once('=').ok_or_else(|| hint.to_string())?;
    let name = name.trim();
    if name.is_empty()
        || !name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        return Err(format!("invalid parameter name '{name}'; {hint}"));
    }
    let split = rest
        .split_once('\u{00b1}')
        .or_else(|| rest.split_once("+/-"))
        .or_else(|| rest.split_once("+-"))
        .ok_or_else(|| hint.to_string())?;
    let nominal: f64 = split
        .0
        .trim()
        .parse()
        .map_err(|_| format!("nominal value '{}' is not a number; {hint}", split.0.trim()))?;
    let sigma: f64 = split
        .1
        .trim()
        .parse()
        .map_err(|_| format!("sigma '{}' is not a number; {hint}", split.1.trim()))?;
    if !nominal.is_finite() || !sigma.is_finite() {
        return Err(format!("nominal value and sigma must be finite; {hint}"));
    }
    if sigma < 0.0 {
        return Err(format!("sigma must be non-negative, got {sigma}"));
    }
    Ok(ParamSpec {
        name: name.to_string(),
        nominal,
        sigma,
    })
}

/// Whether an initial-value expression is a plain numeric literal,
/// optionally carrying a unit (1, 1<m>). Only then can the
/// uncertainty study rewrite it honestly.
fn is_plain_number(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Number(_) => true,
        ExprKind::Quantity { value, .. } => is_plain_number(value),
        _ => false,
    }
}

fn replace_numeric_literal(expr: &Expr, text: &str) -> Option<Expr> {
    match &expr.kind {
        ExprKind::Number(_) => Some(Expr::new(ExprKind::Number(text.to_string()), expr.span)),
        ExprKind::Quantity { value, unit } => Some(Expr::new(
            ExprKind::Quantity {
                value: Box::new(replace_numeric_literal(value, text)?),
                unit: unit.clone(),
            },
            expr.span,
        )),
        _ => None,
    }
}

/// Standard-normal draw (Box-Muller) keeping the spare value between
/// calls, so a seeded monte_carlo draw sequence is deterministic.
fn next_normal(rng: &mut physis_core::SimpleRng, spare: &RefCell<Option<f64>>) -> f64 {
    if let Some(z) = spare.borrow_mut().take() {
        return z;
    }
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    let radius = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    *spare.borrow_mut() = Some(radius * theta.sin());
    radius * theta.cos()
}

fn run_perturbed_many(
    items: &[Item],
    replacements: &[(String, f64)],
    observable: &str,
) -> Result<f64, String> {
    for (param_name, sampled) in replacements {
        if !sampled.is_finite() {
            return Err(format!("sampled value for '{param_name}' is non-finite"));
        }
    }
    let mut perturbed = items.to_vec();
    for (param_name, sampled) in replacements {
        let text = format!("{sampled}");
        for item in &mut perturbed {
            if let Item::Field(field) = item
                && &field.name == param_name
                && let Some(init) = &mut field.init
                && let Some(replacement) = replace_numeric_literal(init, &text)
            {
                *init = replacement;
            }
        }
    }
    let config = crate::lower::lower_with_grid(&perturbed, None)
        .map_err(|error| format!("perturbed model failed to lower: {error}"))?;
    let means = run_field_means(&config)?;
    let (_, value) = select_mean(&means, Some(observable))?;
    Ok(value)
}

fn run_perturbed(
    items: &[Item],
    param_name: &str,
    sampled: f64,
    observable: &str,
) -> Result<f64, String> {
    run_perturbed_many(items, &[(param_name.to_string(), sampled)], observable)
}

/// physis uncertainty <file> --param name=value±sigma [--samples N]
/// [--seed S] [--observable field]: for each seeded Gaussian sample,
/// rewrites the named field initial literal in the AST, lowers and
/// runs the equation program, and summarizes the observable mean
/// with physis-validation.
pub(crate) fn uncertainty(
    path: &Path,
    param_arg: &str,
    samples: usize,
    seed: u64,
    observable: Option<&str>,
) -> u8 {
    let spec = match parse_param_spec(param_arg) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    if samples == 0 {
        eprintln!("error: --samples must be at least 1");
        return 2;
    }
    let source = match crate::read_source(path) {
        Ok(source) => source,
        Err(status) => return status,
    };
    let items = match physis_syntax::parse(&source) {
        Ok(items) => items,
        Err(errors) => {
            eprint!("{}", crate::render_diagnostics(path, &source, &errors));
            return 2;
        }
    };
    use physis_physir::check::check as check_items;
    let (rendered, failed) = crate::render_check_diagnostics(path, &source, &check_items(&items));
    eprint!("{rendered}");
    if failed {
        return 2;
    }
    let observable_name = observable.unwrap_or(&spec.name).to_string();
    let mut declares_param = false;
    let mut rewritable = false;
    for item in &items {
        if let Item::Field(field) = item
            && field.name == spec.name
        {
            declares_param = true;
            if field.init.as_ref().is_some_and(is_plain_number) {
                rewritable = true;
            }
        }
    }
    if !declares_param {
        eprintln!(
            "error: uncertainty: the model declares no field named '{}' to perturb",
            spec.name
        );
        return 2;
    }
    if !rewritable {
        eprintln!(
            "error: uncertainty: field '{}' does not have a plain numeric literal initial value (e.g. 1<m>) that can be rewritten per sample; this study only supports that form",
            spec.name
        );
        return 2;
    }
    let nominal_config = match crate::lower::lower_with_grid(&items, None) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("error: uncertainty: the model failed to lower: {error}");
            return 2;
        }
    };
    let nominal_means = match run_field_means(&nominal_config) {
        Ok(means) => means,
        Err(error) => {
            eprintln!("error: uncertainty: {error}");
            return 2;
        }
    };
    if let Err(error) = select_mean(&nominal_means, Some(&observable_name)) {
        eprintln!("error: uncertainty: {error}");
        return 2;
    }
    let spare: RefCell<Option<f64>> = RefCell::new(None);
    let failure: RefCell<Option<String>> = RefCell::new(None);
    let draw = |rng: &mut physis_core::SimpleRng| -> f64 {
        if failure.borrow().is_some() {
            return 0.0;
        }
        let sampled = spec.nominal + spec.sigma * next_normal(rng, &spare);
        match run_perturbed(&items, &spec.name, sampled, &observable_name) {
            Ok(value) => value,
            Err(error) => {
                *failure.borrow_mut() = Some(error);
                f64::NAN
            }
        }
    };
    let stats = physis_validation::uq::monte_carlo(draw, samples, seed);
    if let Some(message) = failure.into_inner() {
        eprintln!("error: uncertainty: {message}");
        return 2;
    }
    let stats = match stats {
        Ok(stats) => stats,
        Err(error) => {
            eprintln!("error: uncertainty: {error}");
            return 2;
        }
    };
    println!("observable: {observable_name}");
    println!("param: {} = {} ±{}", spec.name, spec.nominal, spec.sigma);
    println!("samples: {samples}");
    println!("seed: {seed}");
    println!("mean: {}", stats.mean);
    println!("std: {}", stats.std);
    println!("min: {}", stats.min);
    println!("max: {}", stats.max);
    for (level, value) in &stats.quantiles {
        println!("q{level}: {value}");
    }
    0
}

fn parse_dataset(text: &str) -> Result<Vec<(String, f64, f64)>, String> {
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !saw_header {
            let columns: Vec<&str> = line.split(',').map(str::trim).collect();
            if columns != ["field", "value", "uncertainty"] {
                return Err(format!(
                    "dataset header must be 'field,value,uncertainty', got '{line}'"
                ));
            }
            saw_header = true;
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(format!(
                "dataset line {} must have three columns 'field,value,uncertainty', got '{line}'",
                index + 1
            ));
        }
        let field = parts[0].to_string();
        if field.is_empty() {
            return Err(format!(
                "dataset line {} has an empty field name",
                index + 1
            ));
        }
        let value: f64 = parts[1].parse().map_err(|_| {
            format!(
                "dataset line {}: value '{}' is not a number",
                index + 1,
                parts[1]
            )
        })?;
        let uncertainty: f64 = parts[2].parse().map_err(|_| {
            format!(
                "dataset line {}: uncertainty '{}' is not a number",
                index + 1,
                parts[2]
            )
        })?;
        if !value.is_finite() || !uncertainty.is_finite() {
            return Err(format!(
                "dataset line {} has a non-finite value or uncertainty",
                index + 1
            ));
        }
        if uncertainty < 0.0 {
            return Err(format!(
                "dataset line {}: uncertainty must be non-negative, got {uncertainty}",
                index + 1
            ));
        }
        rows.push((field, value, uncertainty));
    }
    if !saw_header {
        return Err(
            "dataset is empty; expected a 'field,value,uncertainty' header row".to_string(),
        );
    }
    if rows.is_empty() {
        return Err("dataset contains no measurement rows".to_string());
    }
    Ok(rows)
}

/// physis validate <file> --dataset <csv> [--observable field]:
/// runs the equation program once and compares, per CSV row, the
/// final mean of the row field against the measurement with
/// physis_validation::experiment::compare. Printed report keys are
/// `n`, `n_with_uncertainty`, `bias`, `rmse`, `tolerance_coverage`,
/// `chi2` and `chi2_per_observation`. `tolerance_coverage` is the
/// fraction of observations inside the stated `2 * uncertainty` band (a
/// descriptive tolerance fraction, not a statistical 1-sigma/2-sigma
/// coverage probability); `chi2` is the raw sum of squared normalised
/// residuals and `chi2_per_observation` divides it by the observation
/// count, so it is not a reduced chi-square (the fitted-parameter count
/// is not known here).
pub(crate) fn validate(path: &Path, dataset: &Path, observable: Option<&str>) -> u8 {
    let text = match fs::read_to_string(dataset) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: {}: {error}", dataset.display());
            return 2;
        }
    };
    let rows = match parse_dataset(&text) {
        Ok(rows) => rows,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    if let Some(expected) = observable
        && let Some(row) = rows.iter().find(|(field, _, _)| field != expected)
    {
        eprintln!(
            "error: --observable {expected} but the dataset row for field '{}' names a different field",
            row.0
        );
        return 2;
    }
    let config = match solver_config_from_path(path, None) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let means = match run_field_means(&config) {
        Ok(means) => means,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let mut predictions = Vec::with_capacity(rows.len());
    let mut measurements = Vec::with_capacity(rows.len());
    for (field, value, uncertainty) in &rows {
        match select_mean(&means, Some(field)) {
            Ok((_, prediction)) => {
                predictions.push(prediction);
                measurements.push(physis_validation::experiment::Measurement {
                    label: field.clone(),
                    value: *value,
                    uncertainty: *uncertainty,
                });
            }
            Err(error) => {
                eprintln!("error: {error}");
                return 2;
            }
        }
    }
    let report = match physis_validation::experiment::compare(&predictions, &measurements) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    match observable {
        Some(name) => println!("field: {name}"),
        None => println!("field: per-row fields"),
    }
    println!("n: {}", report.n);
    println!("n_with_uncertainty: {}", report.n_with_uncertainty);
    println!("bias: {}", report.bias);
    println!("rmse: {}", report.rmse);
    println!("tolerance_coverage: {}", report.tolerance_coverage);
    println!("chi2: {}", report.chi2);
    println!("chi2_per_observation: {}", report.chi2_per_observation);
    0
}

/// Hand scan of a JSON string value for a key.
fn json_string_value(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)? + needle.len();
    let rest = &text[start..];
    let colon = rest.find(':')?;
    let mut chars = rest[colon + 1..].chars();
    while matches!(chars.clone().next(), Some(ch) if ch.is_whitespace()) {
        chars.next();
    }
    if chars.next()? != '"' {
        return None;
    }
    let mut out = String::new();
    let mut escaped = false;
    for ch in chars {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

/// Hand scan of a bare JSON token (number/bool) for a key.
fn json_token_value(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)? + needle.len();
    let rest = &text[start..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let skipped = after.len() - after.trim_start().len();
    let token = after[skipped..].trim_start();
    if token.starts_with('"') || token.starts_with('{') || token.starts_with('[') {
        return None;
    }
    let end = token
        .find([',', '}', ']', '\n', '\r'])
        .unwrap_or(token.len());
    let token = token[..end].trim();
    if token.is_empty() {
        None
    } else {
        Some(token.to_string())
    }
}

/// The bracketed list following a key, e.g. a Zarr shape.
fn json_array_value(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)?;
    let rest = &text[start..];
    let open = rest.find('[')?;
    let close = rest[open..].find(']')? + open;
    Some(rest[open..=close].to_string())
}

fn scan_metrics(text: &str) -> Vec<(String, String)> {
    let mut metrics = Vec::new();
    let Some(metrics_pos) = text.find("\"metrics\"") else {
        return metrics;
    };
    let rest = &text[metrics_pos..];
    let Some(open_rel) = rest.find('{') else {
        return metrics;
    };
    let body = &rest[open_rel + 1..];
    let mut chars = body.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '}' {
            break;
        }
        if ch != '"' {
            continue;
        }
        let mut name = String::new();
        let mut escaped = false;
        let mut closed = false;
        for key_ch in chars.by_ref() {
            if escaped {
                name.push(key_ch);
                escaped = false;
            } else if key_ch == '\\' {
                escaped = true;
            } else if key_ch == '"' {
                closed = true;
                break;
            } else {
                name.push(key_ch);
            }
        }
        if !closed {
            break;
        }
        let mut token = String::new();
        let mut seen_colon = false;
        for value_ch in chars.by_ref() {
            if !seen_colon {
                if value_ch == ':' {
                    seen_colon = true;
                }
                continue;
            }
            if value_ch == ',' || value_ch == '}' {
                if !token.is_empty() {
                    metrics.push((name.clone(), token.clone()));
                }
                if value_ch == '}' {
                    return metrics;
                }
                break;
            }
            if !value_ch.is_whitespace() {
                token.push(value_ch);
            }
        }
    }
    metrics
}

/// physis benchmark --suite scientific [--check]: prints the
/// recorded baselines from docs/benchmarks.json in the repository
/// the current directory belongs to. --check additionally runs
/// cargo run --release -p xtask -- bench --check and propagates
/// its exit code; without cargo that is an explicit error.
pub(crate) fn benchmark(suite: &str, check: bool) -> u8 {
    if suite != "scientific" {
        eprintln!("error: unsupported benchmark suite '{suite}'; only 'scientific' is available");
        return 2;
    }
    let cwd = match env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            eprintln!("error: cannot determine the current directory: {error}");
            return 2;
        }
    };
    let mut root = None;
    for ancestor in cwd.ancestors() {
        if ancestor.join("docs").join("benchmarks.json").is_file() {
            root = Some(ancestor.to_path_buf());
            break;
        }
    }
    let Some(root) = root else {
        eprintln!(
            "error: could not locate docs/benchmarks.json walking up from {}; run benchmark from a Physis repository checkout",
            cwd.display()
        );
        return 2;
    };
    let baseline_path = root.join("docs").join("benchmarks.json");
    let text = match fs::read_to_string(&baseline_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: {}: {error}", baseline_path.display());
            return 2;
        }
    };
    println!("repo_root: {}", root.display());
    if let Some(commit) = json_string_value(&text, "commit") {
        println!("commit: {commit}");
    }
    let metrics = scan_metrics(&text);
    println!("metrics: {}", metrics.len());
    for (name, value) in &metrics {
        println!("metric {name}: {value}");
    }
    if !check {
        return 0;
    }
    let cargo = match env::var("CARGO") {
        Ok(value) if !value.trim().is_empty() => value,
        _ => "cargo".to_string(),
    };
    let mut command = Command::new(&cargo);
    command
        .args(["run", "--release", "-p", "xtask", "--", "bench", "--check"])
        .current_dir(&root);
    match command.status() {
        Ok(status) => match status.code() {
            Some(code) if (0..=255).contains(&code) => u8::try_from(code).unwrap_or(2),
            _ => {
                eprintln!("error: bench --check was terminated without an exit code");
                2
            }
        },
        Err(error) => {
            eprintln!(
                "error: cannot run '{cargo} run --release -p xtask -- bench --check': {error}; cargo is required for --check"
            );
            2
        }
    }
}

fn inspect_zarr(target: &Path) -> u8 {
    let zarr_json = target.join("zarr.json");
    if !zarr_json.is_file() {
        eprintln!(
            "error: unsupported inspect target '{}': directory does not contain zarr.json",
            target.display()
        );
        return 2;
    }
    println!("zarr: {}", target.display());
    if let Ok(text) = fs::read_to_string(&zarr_json)
        && let Some(format) = json_token_value(&text, "zarr_format")
    {
        println!("zarr_format: {format}");
    }
    let entries = match fs::read_dir(target) {
        Ok(entries) => entries,
        Err(error) => {
            eprintln!("error: {}: {error}", target.display());
            return 2;
        }
    };
    let mut arrays: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.join(".zarray").is_file() {
            arrays.push((entry.file_name().to_string_lossy().into_owned(), path));
        }
    }
    arrays.sort_by(|left, right| left.0.cmp(&right.0));
    println!("arrays: {}", arrays.len());
    for (name, path) in &arrays {
        let text = fs::read_to_string(path.join(".zarray")).unwrap_or_default();
        match json_array_value(&text, "shape") {
            Some(shape) => {
                let mut line = format!("array {name}: shape {shape}");
                if let Some(dtype) = json_string_value(&text, "dtype") {
                    line.push_str(&format!(", dtype {dtype}"));
                }
                if let Some(chunks) = json_array_value(&text, "chunks") {
                    line.push_str(&format!(", chunks {chunks}"));
                }
                println!("{line}");
            }
            None => println!("array {name}: shape unknown"),
        }
    }
    0
}

/// physis inspect <target>: a checkpoint JSON gets the same
/// validation and summary as resume, a JSON run report gets its
/// backend/grid/steps/drift keys, and a Zarr directory gets its
/// array shapes. Anything else is an explicit error (status 2).
pub(crate) fn inspect_target(target: &Path) -> u8 {
    let metadata = match fs::metadata(target) {
        Ok(metadata) => metadata,
        Err(error) => {
            eprintln!("error: {}: {error}", target.display());
            return 2;
        }
    };
    if metadata.is_dir() {
        return inspect_zarr(target);
    }
    let text = match fs::read_to_string(target) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: {}: {error}", target.display());
            return 2;
        }
    };
    if text.contains("\"format_version\"") {
        return crate::resume(target, None, false);
    }
    if !text.contains("\"backend\"") {
        eprintln!(
            "error: unsupported inspect target '{}': expected a checkpoint JSON (with format_version), a JSON run report (with backend/grid keys), or a Zarr directory containing zarr.json",
            target.display()
        );
        return 2;
    }
    if let Some(backend) = json_string_value(&text, "backend") {
        println!("backend: {backend}");
    }
    if let Some(solver) = json_string_value(&text, "solver") {
        println!("solver: {solver}");
    }
    if let Some(steps) = json_token_value(&text, "steps") {
        println!("steps: {steps}");
    }
    if let Some(seconds) = json_token_value(&text, "simulated_seconds") {
        println!("simulated_seconds: {seconds}");
    }
    let mut grid_parts = Vec::new();
    for axis in ["nx", "ny", "nz"] {
        if let Some(size) = json_token_value(&text, axis) {
            grid_parts.push(format!("{axis}={size}"));
        }
    }
    if !grid_parts.is_empty() {
        println!("grid: {}", grid_parts.join(", "));
    }
    if let Some(field) = json_string_value(&text, "output_field") {
        println!("output_field: {field}");
    }
    for key in [
        "mass_drift",
        "mass_drift_relative",
        "energy_drift",
        "energy_drift_relative",
    ] {
        if let Some(value) = json_token_value(&text, key) {
            println!("{key}: {value}");
        }
    }
    0
}
fn is_valid_param_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn load_study_items(path: &Path) -> Result<Vec<Item>, u8> {
    let source = crate::read_source(path)?;
    let items = match physis_syntax::parse(&source) {
        Ok(items) => items,
        Err(errors) => {
            eprint!("{}", crate::render_diagnostics(path, &source, &errors));
            return Err(2);
        }
    };
    use physis_physir::check::check as check_items;
    let (rendered, failed) = crate::render_check_diagnostics(path, &source, &check_items(&items));
    eprint!("{rendered}");
    if failed {
        return Err(2);
    }
    Ok(items)
}

fn declared_field_names(items: &[Item]) -> Vec<String> {
    items
        .iter()
        .filter_map(|item| match item {
            Item::Field(field) => Some(field.name.clone()),
            _ => None,
        })
        .collect()
}

fn check_rewritable_fields(items: &[Item], command: &str, names: &[String]) -> Result<(), String> {
    for name in names {
        let field = items.iter().find_map(|item| match item {
            Item::Field(field) if &field.name == name => Some(field),
            _ => None,
        });
        match field {
            None => {
                return Err(format!(
                    "{command}: the model declares no field named '{name}' to rewrite"
                ));
            }
            Some(field) if !field.init.as_ref().is_some_and(is_plain_number) => {
                return Err(format!(
                    "{command}: field '{name}' does not have a plain numeric literal initial value (e.g. 1<m>) that can be rewritten; this study only supports that form"
                ));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

fn check_declared_field(
    items: &[Item],
    command: &str,
    field: &str,
    role: &str,
) -> Result<(), String> {
    let declared = declared_field_names(items);
    if declared.iter().any(|name| name == field) {
        Ok(())
    } else {
        Err(format!(
            "{command}: unknown {role} field '{field}'; declared fields: {}",
            declared.join(", ")
        ))
    }
}

fn parse_sweep_param(argument: &str) -> Result<(String, Vec<f64>), String> {
    let hint = "expected --param NAME=VAL1,VAL2,... e.g. --param displacement=0,0.5,1";
    let (name, rest) = argument.split_once('=').ok_or_else(|| hint.to_string())?;
    let name = name.trim();
    if !is_valid_param_name(name) {
        return Err(format!("invalid parameter name '{name}'; {hint}"));
    }
    if rest.trim().is_empty() {
        return Err(format!("no values in --param '{argument}'; {hint}"));
    }
    let mut values = Vec::new();
    for part in rest.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("empty value in --param '{argument}'; {hint}"));
        }
        let value: f64 = part
            .parse()
            .map_err(|_| format!("value '{part}' is not a number; {hint}"))?;
        if !value.is_finite() {
            return Err(format!("value '{part}' is not finite; {hint}"));
        }
        values.push(value);
    }
    Ok((name.to_string(), values))
}

/// physis sweep <file> --param NAME=VAL1,VAL2,... [--observable FIELD]:
/// for each value, rewrites the named field initial literal in the AST
/// (plain numeric literal initials only, as in uncertainty), re-lowers
/// and runs the equation program in process on the CPU, and prints
/// one line per value with the final mean of the observable field
/// (default: the perturbed field).
pub(crate) fn sweep(path: &Path, param_arg: &str, observable: Option<&str>) -> u8 {
    let (param_name, values) = match parse_sweep_param(param_arg) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let items = match load_study_items(path) {
        Ok(items) => items,
        Err(status) => return status,
    };
    if let Err(error) = check_rewritable_fields(&items, "sweep", std::slice::from_ref(&param_name))
    {
        eprintln!("error: {error}");
        return 2;
    }
    let observable_name = observable.unwrap_or(&param_name).to_string();
    if let Err(error) = check_declared_field(&items, "sweep", &observable_name, "observable") {
        eprintln!("error: {error}");
        return 2;
    }
    let mut rows = Vec::with_capacity(values.len());
    for value in &values {
        let mean =
            match run_perturbed_many(&items, &[(param_name.clone(), *value)], &observable_name) {
                Ok(mean) => mean,
                Err(error) => {
                    eprintln!("error: sweep: {param_name}={value}: {error}");
                    return 2;
                }
            };
        rows.push((*value, mean));
    }
    println!("observable: {observable_name}");
    for (value, mean) in rows {
        println!("{param_name}={value} observable={mean}");
    }
    0
}
struct OptimizeParam {
    name: String,
    initial: f64,
}

fn parse_optimize_params(
    raw_params: &[String],
    flag_initials: &[f64],
) -> Result<Vec<OptimizeParam>, String> {
    if raw_params.is_empty() {
        return Err(
            "optimize needs at least one --param NAME=INIT (or --param NAME with --initial VALUE)"
                .to_string(),
        );
    }
    if raw_params.len() > 3 {
        return Err(format!(
            "optimize supports 1 to 3 params, got {}",
            raw_params.len()
        ));
    }
    for value in flag_initials {
        if !value.is_finite() {
            return Err(format!("--initial value {value} is not finite"));
        }
    }
    let mut parsed: Vec<(String, Option<f64>)> = Vec::with_capacity(raw_params.len());
    for raw in raw_params {
        let (name_text, init_text) = match raw.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (raw.as_str(), None),
        };
        let name = name_text.trim();
        if !is_valid_param_name(name) {
            return Err(format!(
                "invalid parameter name '{name}'; expected --param NAME=INIT e.g. --param displacement=0.5"
            ));
        }
        if parsed.iter().any(|(existing, _)| existing == name) {
            return Err(format!("duplicate --param '{name}'"));
        }
        let initial = match init_text {
            Some(text) => {
                let value: f64 = text.trim().parse().map_err(|_| {
                    format!(
                        "initial value '{}' for param '{name}' is not a number",
                        text.trim()
                    )
                })?;
                if !value.is_finite() {
                    return Err(format!("initial value for param '{name}' is not finite"));
                }
                Some(value)
            }
            None => None,
        };
        parsed.push((name.to_string(), initial));
    }
    let missing = parsed
        .iter()
        .filter(|(_, initial)| initial.is_none())
        .count();
    if missing == 0 && !flag_initials.is_empty() {
        return Err(
            "optimize: --initial conflicts with --param NAME=INIT values; omit --initial when every --param gives its initial value"
                .to_string(),
        );
    }
    if missing > 0 && flag_initials.len() != missing {
        return Err(format!(
            "optimize: --initial VALUE is required once per --param NAME without an =INIT value (expected {missing}, got {}); e.g. --param displacement --initial 0.5",
            flag_initials.len()
        ));
    }
    let mut flag_iter = flag_initials.iter();
    Ok(parsed
        .into_iter()
        .map(|(name, initial)| OptimizeParam {
            name,
            initial: initial
                .or_else(|| flag_iter.next().copied())
                .expect("checked above"),
        })
        .collect())
}

fn parse_optimize_bounds(
    raw_bounds: &[String],
    param_count: usize,
) -> Result<Vec<Option<(f64, f64)>>, String> {
    if raw_bounds.len() > param_count {
        return Err(format!(
            "optimize: --bounds takes at most one LO:HI per --param (got {} for {param_count} param(s))",
            raw_bounds.len()
        ));
    }
    let mut bounds = Vec::with_capacity(param_count);
    for index in 0..param_count {
        match raw_bounds.get(index) {
            None => bounds.push(None),
            Some(raw) => {
                let hint = "expected --bounds LO:HI e.g. --bounds 0:2";
                let (lo_text, hi_text) = raw
                    .split_once(":")
                    .ok_or_else(|| format!("invalid --bounds '{raw}'; {hint}"))?;
                let lo: f64 = lo_text
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid --bounds '{raw}'; {hint}"))?;
                let hi: f64 = hi_text
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid --bounds '{raw}'; {hint}"))?;
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(format!(
                        "invalid --bounds '{raw}'; need finite LO <= HI, {hint}"
                    ));
                }
                bounds.push(Some((lo, hi)));
            }
        }
    }
    Ok(bounds)
}

fn clamp_to_bounds(x: &[f64], bounds: &[Option<(f64, f64)>]) -> Vec<f64> {
    x.iter()
        .zip(bounds.iter())
        .map(|(value, bound)| match bound {
            Some((lo, hi)) => value.clamp(*lo, *hi),
            None => *value,
        })
        .collect()
}
/// physis optimize <file> --param NAME=INIT ... --objective FIELD
/// --mode minimize|maximize [--bounds LO:HI ...] [--tolerance T]:
/// BFGS (physis_equations::optimize::bfgs, finite-difference gradients)
/// over 1 to 3 params. Each evaluation rewrites the named field initial
/// literals (plain numeric literal initials only, as in uncertainty),
/// re-lowers and runs the equation program in process on the CPU, and
/// reads the final mean of the objective field (negated for maximize).
/// Bounds are aligned by param order (a missing trailing bound is
/// unbounded); the initial guess is clamped into its bounds, the
/// objective evaluates parameters as given plus a simple quadratic
/// penalty (1e6 * squared violation) outside the bounds, and the
/// reported result is clamped into its bounds.
pub(crate) fn optimize(
    path: &Path,
    raw_params: &[String],
    flag_initials: &[f64],
    objective: &str,
    mode: &str,
    raw_bounds: &[String],
    tolerance: Option<f64>,
) -> u8 {
    let mode = mode.trim();
    let sign = match mode {
        "minimize" => 1.0,
        "maximize" => -1.0,
        _ => {
            eprintln!("error: optimize: --mode must be minimize or maximize, got '{mode}'");
            return 2;
        }
    };
    let tol = tolerance.unwrap_or(1e-6);
    if !tol.is_finite() || tol <= 0.0 {
        eprintln!("error: optimize: --tolerance must be a positive finite number, got {tol}");
        return 2;
    }
    let params = match parse_optimize_params(raw_params, flag_initials) {
        Ok(params) => params,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let bounds = match parse_optimize_bounds(raw_bounds, params.len()) {
        Ok(bounds) => bounds,
        Err(error) => {
            eprintln!("error: {error}");
            return 2;
        }
    };
    let items = match load_study_items(path) {
        Ok(items) => items,
        Err(status) => return status,
    };
    let names: Vec<String> = params.iter().map(|param| param.name.clone()).collect();
    if let Err(error) = check_rewritable_fields(&items, "optimize", &names) {
        eprintln!("error: {error}");
        return 2;
    }
    if let Err(error) = check_declared_field(&items, "optimize", objective, "objective") {
        eprintln!("error: {error}");
        return 2;
    }
    let initial_values: Vec<f64> = params.iter().map(|param| param.initial).collect();
    let x0 = clamp_to_bounds(&initial_values, &bounds);
    let initial_replacements: Vec<(String, f64)> =
        names.iter().cloned().zip(x0.iter().copied()).collect();
    if let Err(error) = run_perturbed_many(&items, &initial_replacements, objective) {
        eprintln!("error: optimize: {error}");
        return 2;
    }
    let failure: RefCell<Option<String>> = RefCell::new(None);
    let objective_fn = |x: &[f64]| -> f64 {
        if x.len() != names.len() || x.iter().any(|value| !value.is_finite()) {
            return f64::INFINITY;
        }
        let clamped = clamp_to_bounds(x, &bounds);
        let mut penalty = 0.0;
        for ((value, clipped), bound) in x.iter().zip(clamped.iter()).zip(bounds.iter()) {
            if bound.is_some() {
                let violation = value - clipped;
                penalty += 1_000_000.0 * violation * violation;
            }
        }
        let replacements: Vec<(String, f64)> =
            names.iter().cloned().zip(x.iter().copied()).collect();
        match run_perturbed_many(&items, &replacements, objective) {
            Ok(value) => sign * value + penalty,
            Err(error) => {
                *failure.borrow_mut() = Some(error);
                f64::INFINITY
            }
        }
    };
    // Cap taken steps: every evaluation is a full in-process model run,
    // and a linear objective (or an optimum on a bound) never reaches
    // the gradient tolerance, so 100 steps would mostly re-run the
    // model at essentially the same point.
    let result = physis_equations::optimize::bfgs(&objective_fn, &x0, tol, 30);
    if result.x.len() != names.len() || result.x.iter().any(|value| !value.is_finite()) {
        let message = failure
            .borrow_mut()
            .take()
            .unwrap_or_else(|| "optimizer produced a non-finite result".to_string());
        eprintln!("error: optimize: {message}");
        return 2;
    }
    let clamped = clamp_to_bounds(&result.x, &bounds);
    let replacements: Vec<(String, f64)> =
        names.iter().cloned().zip(clamped.iter().copied()).collect();
    let objective_value = match run_perturbed_many(&items, &replacements, objective) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("error: optimize: {error}");
            return 2;
        }
    };
    println!("objective: {objective}");
    println!("mode: {mode}");
    for (name, value) in names.iter().zip(clamped.iter()) {
        println!("{name}={value}");
    }
    println!("objective_value: {objective_value}");
    println!("iterations: {}", result.iterations);
    println!("converged: {}", result.converged);
    0
}
