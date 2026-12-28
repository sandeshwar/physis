//! Graphics-dependent execution stays separate from the CPU-only FFI.
use crate::lower::EquationConfig;
use crate::simulate::{FrameSink, Outcome, equations};
use physis_gpu::{Device, DiffusionStepper};

pub(crate) fn execute(
    config: &EquationConfig,
    cap: Option<u32>,
    device: &Device,
    sink: &mut dyn FrameSink,
) -> Result<Outcome, String> {
    let p = &config.program;
    let plan = p.uniform_diffusion()?;
    let grid = p.grid();
    let mut result = physis_equations::run(p, Some(0), |_, _, _| Ok(()))?;
    let duration = p.duration();
    let limit = cap.unwrap_or(u32::MAX) as usize;
    if cap.is_none() && duration / plan.step > u32::MAX as f64 {
        return Err("GPU diffusion requires a shorter interval or an explicit step cap".into());
    }
    let mut solver = DiffusionStepper::new(
        device,
        grid.shape,
        grid.periodic,
        &result.values[plan.field],
        plan.source * duration.min(plan.step * limit as f64),
    )
    .map_err(|e| e.to_string())?;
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
                .advance(
                    plan.rates.map(|rate| rate * interval),
                    plan.source * interval,
                    steps,
                )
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
            result.values[plan.field] = solver.read().map_err(|e| e.to_string())?;
            if record {
                sink.record(
                    result.steps,
                    time,
                    &equations::frame(config, &result.values[config.output])?,
                )?;
            }
        }
    }
    let backend = format!("gpu ({})", device.info().backend).to_lowercase();
    equations::summarize(config, result, backend)
}
