//! Simulate one horizontal component of a uniformly excited building.
//! cargo run --release -p physis-sim --example earthquake -- --help
use physis_sim::seismic::{Building, Record, Storey};
use std::{
    fs::File,
    io::{self, BufRead, BufWriter, Write},
    path::PathBuf,
};

const USAGE: &str =
    "earthquake [--storeys 8] [--height 3.2] [--mass 100000] [--stiffness 120000000]
  [--damping 0.05] [--gravity 9.81] [--sample-dt 0.01] [--step 0.002] [--tail 10]
  [--record file.txt | --peak 3 --frequency 1.5]
Inputs use SI units. A record contains one acceleration per line (m/s²).
Without a file the source is a synthetic Ricker pulse. CSV goes to stdout.";

struct Settings {
    storeys: usize,
    floor: Storey,
    damping: f64,
    gravity: f64,
    interval: f64,
    step: f64,
    tail: f64,
    record: Option<PathBuf>,
    peak: f64,
    frequency: f64,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Settings, String> {
    let mut s = Settings {
        storeys: 8,
        floor: Storey {
            height: 3.2,
            mass: 100000.,
            stiffness: 120e6,
        },
        damping: 0.05,
        gravity: 9.81,
        interval: 0.01,
        step: 0.002,
        tail: 10.,
        record: None,
        peak: 3.,
        frequency: 1.5,
    };
    let mut synthetic = false;
    while let Some(key) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        let number = || {
            value
                .parse::<f64>()
                .map_err(|_| format!("invalid value for {key}"))
        };
        match key.as_str() {
            "--record" => s.record = Some(PathBuf::from(&value)),
            "--storeys" => s.storeys = value.parse().map_err(|_| "invalid storey count")?,
            "--height" => s.floor.height = number()?,
            "--mass" => s.floor.mass = number()?,
            "--stiffness" => s.floor.stiffness = number()?,
            "--damping" => s.damping = number()?,
            "--gravity" => s.gravity = number()?,
            "--sample-dt" => s.interval = number()?,
            "--step" => s.step = number()?,
            "--tail" => s.tail = number()?,
            "--peak" => {
                s.peak = number()?;
                synthetic = true;
            }
            "--frequency" => {
                s.frequency = number()?;
                synthetic = true;
            }
            _ => return Err(format!("unknown option {key}\n{USAGE}")),
        }
    }
    if s.record.is_some() && synthetic {
        return Err("choose either --record or a synthetic pulse".into());
    }
    if !((1..=4096).contains(&s.storeys)
        && s.tail >= 0.
        && s.tail.is_finite()
        && s.step > 0.
        && s.step.is_normal())
    {
        return Err("use 1 to 4096 storeys, nonnegative tail and positive step".into());
    }
    Ok(s)
}

fn read_record(input: impl BufRead, dt: f64) -> Result<Record, String> {
    let mut samples = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        let entry = line.split('#').next().unwrap_or("").trim();
        if entry.is_empty() {
            continue;
        }
        if samples.len() >= 1_000_001 {
            return Err("over one million record intervals".into());
        }
        let a = entry
            .parse::<f64>()
            .map_err(|_| format!("expected one acceleration on line {}", i + 1))?;
        samples.push(a);
    }
    Record::new(dt, samples)
}

fn run(s: Settings, mut output: impl Write) -> Result<(), String> {
    let mut model = Building::new(&vec![s.floor; s.storeys], s.gravity, s.damping)?;
    let record = if let Some(path) = s.record {
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        read_record(io::BufReader::new(file), s.interval)?
    } else {
        Record::ricker(s.interval, s.frequency, s.peak)?
    };
    // Uniform building bound omega_max <= 2 sqrt(k/m). Hit every
    // acceleration sample and resolve the shortest undamped period.
    let cap = s.step.min(0.05 * (s.floor.mass / s.floor.stiffness).sqrt());
    let substeps = (s.interval / cap).ceil().max(1.);
    let dt = s.interval / substeps;
    let forcing = (record.duration() / s.interval).round() * substeps;
    let total = forcing + (s.tail / dt).ceil();
    if !dt.is_normal() || total > 10_000_000. || total * s.storeys as f64 > 100_000_000. {
        return Err("time history too large, use shorter inputs or fewer floors".into());
    }
    model.set_ground_acceleration(record.acceleration(0.))?;
    writeln!(output,"time_s,ground_m_s2,roof_relative_m,roof_absolute_m_s2,base_shear_N,max_abs_drift_ratio,critical_storey,mechanical_J,dissipated_J,input_J").map_err(|e|e.to_string())?;
    let mut peak_drift = 0_f64;
    let mut peak_roof = 0_f64;
    let mut peak_shear = 0_f64;
    for step in 0..=total as usize {
        let time = if step == forcing as usize {
            record.duration()
        } else {
            step as f64 * dt
        };
        let ground = record.acceleration(time);
        if step == forcing as usize + 1 {
            model.set_ground_acceleration(0.)?;
        }
        if step > 0 {
            model.step(dt, ground)?;
        }
        let roof = model.displacements()[s.storeys - 1];
        let absolute = model.accelerations()[s.storeys - 1] + ground;
        let (index, drift) = model
            .drifts()
            .iter()
            .enumerate()
            .map(|(i, x)| (i + 1, x.abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        peak_roof = peak_roof.max(roof.abs());
        peak_drift = peak_drift.max(drift);
        peak_shear = peak_shear.max(model.base_shear().abs());
        writeln!(
            output,
            "{time},{ground},{roof},{absolute},{},{drift},{index},{},{},{}",
            model.base_shear(),
            model.energy(),
            model.dissipated_energy(),
            model.input_work()
        )
        .map_err(|e| e.to_string())?;
    }
    output.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "{} floors, dt {dt:.7} s, fundamental period {:.6} s, peak roof movement {peak_roof:.6} m, peak drift {:.6}%, peak base shear {peak_shear:.2} N",
        s.storeys,
        model.period(),
        100. * peak_drift
    );
    Ok(())
}

fn main() -> Result<(), String> {
    if std::env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let settings = parse(std::env::args().skip(1))?;
    run(settings, BufWriter::new(io::stdout().lock()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn file_has_accelerations_in_si_and_optional_comments() {
        let record = read_record(&b"# test\n0.0\n1.5 # peak\n-0.5"[..], 0.01).unwrap();
        assert_eq!(record.acceleration(0.01), 1.5);
        assert!(read_record(&b"0,1\n1,2\n"[..], 0.01).is_err());
    }

    #[test]
    fn csv_contains_the_initial_state_and_the_complete_motion() {
        let settings = parse(
            ["--tail", "0", "--storeys", "2"]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap();
        let mut output = Vec::new();
        run(settings, &mut output).unwrap();
        let csv = String::from_utf8(output).unwrap();
        let rows: Vec<_> = csv.lines().collect();
        assert_eq!(rows.len(), 268 * 7 + 2);
        let last: Vec<f64> = rows
            .last()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(last.len(), 10);
        assert!((last[7] + last[8] - last[9]).abs() < 1e-6);
    }
}
