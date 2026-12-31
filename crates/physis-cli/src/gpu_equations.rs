//! Graphics-dependent execution stays separate from the CPU-only FFI.
use crate::lower::EquationConfig;
use crate::simulate::{FrameSink, Outcome};
use physis_gpu::{Device, DiffusionRow, DiffusionStepper};
use physis_runtime::equations;

pub(crate) fn execute(
    config: &EquationConfig,
    cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let p = &config.program;
    let plan = p.uniform_system()?;
    let grid = p.grid();
    let mut result = physis_equations::run(p, Some(0), |_, _, _| Ok(()))?;
    let duration = p.duration();
    let limit = cap.unwrap_or(u32::MAX) as usize;
    if cap.is_none() && duration / plan.step > u32::MAX as f64 {
        return Err("GPU diffusion requires a shorter interval or an explicit step cap".into());
    }
    let horizon = duration.min(plan.step * limit as f64);
    let inputs = plan
        .components
        .iter()
        .map(|row| (result.values[row.field].as_slice(), row.source * horizon))
        .collect::<Vec<_>>();
    let rows = plan
        .components
        .iter()
        .map(|row| DiffusionRow {
            rates: row.rates,
            source: row.source,
            reactions: &row.reactions,
        })
        .collect::<Vec<_>>();
    let mut solver = DiffusionStepper::new_many_with_mask(
        device,
        grid.shape,
        grid.periodic,
        &inputs,
        plan.mask.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    if plan.stages == 3 {
        solver = solver.with_three_stages().map_err(|e| e.to_string())?;
    }
    let mut pending = 0;
    let mut clock_error = 0.;
    while result.time < duration && result.steps < limit {
        let remaining = duration - result.time;
        let dt = remaining.min(plan.step);
        let time = if remaining - dt <= 8. * f64::EPSILON * duration {
            duration
        } else {
            result.time + (dt - clock_error)
        };
        if time <= result.time {
            return Err("GPU equation time stalled".into());
        }
        clock_error = (time - result.time) - (dt - clock_error);
        let mut advance = |interval, steps| {
            solver
                .advance_many(&rows, interval, steps)
                .map_err(|e| e.to_string())
        };
        if dt != plan.step && pending > 0 {
            advance(plan.step, pending)?;
            pending = 0;
        }
        pending += 1;
        result.time = time;
        result.steps += 1;
        result.max_courant = result.max_courant.max(dt * plan.outflow);
        let done = time == duration || result.steps == limit;
        let record = sink.due(result.steps);
        if done || record {
            advance(dt, pending)?;
            pending = 0;
            let values = solver.read_many().map_err(|e| e.to_string())?;
            for (row, v) in plan.components.iter().zip(values) {
                result.values[row.field] = v;
            }
            if record {
                sink.record(
                    result.steps,
                    time,
                    &equations::frame(config, &result.values, time)?,
                )?;
            }
        }
    }
    let backend = format!("gpu ({})", device.info().backend).to_lowercase();
    equations::summarize(config, result, backend)
}
