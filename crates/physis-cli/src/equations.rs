//! Adapters between reusable equation programs and the CLI/FFI reporting layer.
use std::fmt::{self, Write};
use std::time::Duration;

use physis_discir::{Grid2D, Grid3D, KahanSum, Location, Location3D, Scalar2D, Scalar3D};

use super::{FinalField, FrameSink, Outcome, json_number, json_string};
use crate::lower::EquationConfig;

#[derive(Debug)]
pub(crate) struct Report {
    integrator: physis_equations::Integrator,
    fields: Vec<Summary>,
    /// Final values for `--checkpoint-out`: a `values` entry mirroring
    /// the selected output field, followed by every declared field
    /// under its own name.
    final_values: Vec<(String, Vec<f64>)>,
}

impl Report {
    /// The final field values carried for checkpoint writing.
    pub(crate) fn checkpoint_fields(&self) -> &[(String, Vec<f64>)] {
        &self.final_values
    }
}

#[derive(Debug)]
struct Summary {
    min: f64,
    max: f64,
    mean: f64,
    initial_integral: f64,
    integral: f64,
}

pub(crate) fn frame(config: &EquationConfig, values: &[f64]) -> Result<FinalField, String> {
    let g = config.program.grid();
    let name = config.program.fields()[config.output].name.clone();
    let [nx, ny, nz] = g.shape;
    let [x, y, z] = g.origin;
    let [hx, hy, hz] = g.spacing;
    let (x1, y1, z1) = (x + nx as f64 * hx, y + ny as f64 * hy, z + nz as f64 * hz);
    if g.dim == 2 {
        let grid = Grid2D::new(x, y, x1, y1, nx, ny).map_err(|err| err.to_string())?;
        let mut field = Scalar2D::new(grid, Location::Cell);
        for (i, &value) in values.iter().enumerate() {
            field.set(i % nx, i / nx, [value]);
        }
        Ok(FinalField::TwoD { name, field })
    } else {
        let grid = Grid3D::new(x, y, z, x1, y1, z1, nx, ny, nz).map_err(|err| err.to_string())?;
        let mut field = Scalar3D::new(grid, Location3D::Cell);
        for (i, &value) in values.iter().enumerate() {
            field.set(i % nx, i / nx % ny, i / (nx * ny), [value]);
        }
        Ok(FinalField::ThreeD { name, field })
    }
}

pub(super) fn execute(
    config: &EquationConfig,
    cap: Option<u32>,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let result = physis_equations::run(&config.program, cap, |step, time, values| {
        if sink.due(step) {
            sink.record(step, time, &frame(config, &values[config.output])?)?;
        }
        Ok(())
    })?;
    summarize(config, result, "cpu".into())
}

pub(crate) fn summarize(
    config: &EquationConfig,
    result: physis_equations::Solution,
    backend: String,
) -> Result<Outcome, String> {
    let volume = config.program.grid().spacing.iter().product::<f64>();
    let mut summaries = Vec::new();
    let active = config.program.active_cells();
    for (values, &initial_integral) in result.values.iter().zip(&result.initial_integrals) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut total = KahanSum::new();
        let mut mean = KahanSum::new();
        for (i, &v) in values.iter().enumerate() {
            if config.program.active_mask().is_some_and(|m| !m[i]) {
                continue;
            }
            min = min.min(v);
            max = max.max(v);
            total.add(v * volume);
            mean.add(v / active as f64);
        }
        let integral = total.value();
        let mean = mean.value();
        if !integral.is_finite() || !mean.is_finite() {
            return Err("non-finite equation field summary".into());
        }
        summaries.push(Summary {
            min,
            max,
            mean,
            initial_integral,
            integral,
        });
    }
    let mut final_values = Vec::with_capacity(result.values.len() + 1);
    final_values.push(("values".to_string(), result.values[config.output].clone()));
    for (field, values) in config.program.fields().iter().zip(&result.values) {
        final_values.push((field.name.clone(), values.clone()));
    }
    Ok(Outcome {
        backend,
        steps: result.steps,
        simulated_seconds: result.time,
        max_courant: result.max_courant,
        conservation: Default::default(),
        sphere_mean: 0.,
        water_mean: 0.,
        elapsed: Duration::ZERO,
        reaction: None,
        reaction_spatial3d: None,
        flow: None,
        flow3d: None,
        channel: None,
        mpm: None,
        population: None,
        surrogate: None,
        equations: Some(Report {
            integrator: result.integrator,
            fields: summaries,
            final_values,
        }),
        field: Some(frame(config, &result.values[config.output])?),
    })
}

pub(super) fn report(
    f: &mut fmt::Formatter<'_>,
    config: &EquationConfig,
    outcome: &Outcome,
) -> fmt::Result {
    let p = &config.program;
    let g = p.grid();
    let report = outcome.equations.as_ref().expect("equation results");
    writeln!(f, "solver: compiled finite volume ({})", report.integrator)?;
    writeln!(f, "backend: {}", outcome.backend)?;
    writeln!(
        f,
        "grid: {} cells",
        g.shape[..g.dim]
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" x ")
    )?;
    if p.active_mask().is_some() {
        writeln!(f, "active cells: {}", p.active_cells())?;
    }
    writeln!(f, "steps: {}", outcome.steps)?;
    writeln!(f, "simulated seconds: {}", outcome.simulated_seconds)?;
    writeln!(f, "max CFL: {}", outcome.max_courant)?;
    for (field, summary) in p.fields().iter().zip(&report.fields) {
        writeln!(
            f,
            "{} (SI): min {}, mean {}, max {}, integral {} -> {}",
            field.name,
            summary.min,
            summary.mean,
            summary.max,
            summary.initial_integral,
            summary.integral
        )?;
    }
    Ok(())
}

pub(super) fn json(out: &mut String, config: &EquationConfig, outcome: &Outcome) {
    let p = &config.program;
    let g = p.grid();
    let report = outcome.equations.as_ref().expect("equation results");
    writeln!(
        out,
        "  \"solver\": \"compiled finite volume ({})\",",
        report.integrator
    )
    .unwrap();
    let boundary = if g.periodic { "periodic" } else { "no_flux" };
    writeln!(out, "  \"boundary\": \"{boundary}\",").unwrap();
    writeln!(
        out,
        "  \"output_field\": {},",
        json_string(&p.fields()[config.output].name)
    )
    .unwrap();
    if p.active_mask().is_some() {
        writeln!(out, "  \"active_cells\": {},", p.active_cells()).unwrap();
    }
    out.push_str("  \"grid\": {");
    for (i, axis) in ["x", "y", "z"].into_iter().take(g.dim).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(
            out,
            "\"n{axis}\": {}, \"d{axis}\": {}",
            g.shape[i],
            json_number(g.spacing[i])
        )
        .unwrap();
    }
    out.push_str("},\n  \"fields\": {");
    for (i, (field, s)) in p.fields().iter().zip(&report.fields).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let ops = p
            .operators(i)
            .map(json_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            out,
            concat!(
                "\n    {}: {{\"declared_unit\": {}, \"evolved\": {}, \"operators\": [{}], ",
                "\"min_si\": {}, \"mean_si\": {}, \"max_si\": {}, ",
                "\"initial_integral_si\": {}, \"integral_si\": {}}}"
            ),
            json_string(&field.name),
            json_string(&field.unit),
            p.evolved().any(|id| id == i),
            ops,
            json_number(s.min),
            json_number(s.mean),
            json_number(s.max),
            json_number(s.initial_integral),
            json_number(s.integral)
        )
        .unwrap();
    }
    out.push_str("\n  },\n");
}
