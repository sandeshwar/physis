//! Reproducible coupled scenario with snapshot export. The bounded benchmark
//! buffers observations so solver failure cannot leave a plausible short run.
use physis_sim::{
    coast::{Run, Snapshot},
    seismic::Record,
};
use std::{fmt::Write, fs::File, io::Write as _, path::PathBuf};

#[derive(Debug, clap::Args)]
pub(super) struct Args {
    /// Simulated seconds, 1 to 20
    #[arg(long, default_value_t = 16)]
    seconds: u32,
    /// Initial eastward wind, m/s
    #[arg(long, default_value_t = 8., allow_hyphen_values = true)]
    wind: f64,
    /// Peak ground acceleration in m/s², 0 to 5
    #[arg(long, default_value_t = 2.5)]
    quake: f64,
    /// Recorded eastward ground acceleration in m/s², one sample per line at 100 Hz
    #[arg(long, conflicts_with = "quake")]
    record: Option<PathBuf>,
    /// Elevation CSV in metres, 65 rows south to north with 65 columns west to east
    #[arg(long)]
    terrain: Option<PathBuf>,
    /// Export 10 Hz observations to a new CSV
    #[arg(long)]
    csv: Option<PathBuf>,
}

impl Args {
    pub fn run(&self) -> u8 {
        let config = Run {
            seconds: self.seconds,
            wind: self.wind,
            peak_acceleration: self.quake,
        };
        let mut csv =
            String::from("time_s,kind,id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,measurement_si\n");
        let results = (|| {
            let heights = self
                .terrain
                .as_ref()
                .map(|file| samples(file, 65, 65))
                .transpose()?;
            let motion = self
                .record
                .as_ref()
                .map(|file| {
                    let a = samples(file, 1, 2001)?;
                    Record::new(0.01, a)
                })
                .transpose()?;
            config.simulate_site(heights, motion, |s| {
                if self.csv.is_some() {
                    record(&mut csv, s).map_err(|e| e.to_string())?;
                }
                Ok(())
            })
        })();
        let r = match results {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: environment: {e}");
                return 2;
            }
        };
        if let Some(path) = &self.csv
            && let Err(e) = File::create_new(path).and_then(|mut f| f.write_all(csv.as_bytes()))
        {
            eprintln!("error: {}: {e}", path.display());
            return 2;
        }
        println!(
            concat!(
                "{{\"seconds\":{},\"gravity_m_s2\":{},\"solar_flux_w_m2\":{},\"contact_count\":{},",
                "\"peak_roof_m\":{},\"peak_tree_m\":{},\"peak_storey_drift\":{},\"min_clearance_m\":{},",
                "\"relative_atmosphere_water_error\":{},\"final_cloud_kg\":{},\"max_rock_travel_m\":{}}}"
            ),
            self.seconds,
            r.gravity,
            r.incident_flux,
            r.contacts,
            r.peak_roof_motion,
            r.peak_tree_motion,
            r.peak_storey_drift,
            r.min_clearance,
            r.relative_water_error,
            r.final_cloud_kg,
            r.max_rock_travel
        );
        0
    }
}

fn record(csv: &mut String, s: Snapshot<'_>) -> std::fmt::Result {
    let mut row = |kind: &str, i: usize, p: [f64; 3], v: [f64; 3], m: f64| {
        let [x, y, z] = p;
        let [u, v, w] = v;
        writeln!(csv, "{},{kind},{i},{x},{y},{z},{u},{v},{w},{m}", s.time)
    };
    let zero = [0.; 3];
    if s.time == 0. {
        for (i, &p) in s.terrain.mesh().vertices().iter().enumerate() {
            row("terrain", i, p, zero, 0.)?;
        }
    }
    for (i, b) in s.orbits.bodies().iter().enumerate() {
        row("orbit", i, b.position, b.velocity, b.mass)?;
    }
    let a = s.aircraft;
    row("aircraft", 0, a.position, a.velocity, s.solar_flux)?;
    for (i, b) in s.rocks.iter().enumerate() {
        row("rock", i, b.position, b.velocity, b.mass)?;
    }
    for (i, f) in s.fish.iter().enumerate() {
        row("fish", i, f.position, f.velocity, 0.)?;
    }
    for (i, ([x, y, z], tree)) in s.trees.iter().enumerate() {
        row(
            "tree",
            i,
            [x + tree.displacement(), *y, z + 10.],
            [tree.velocity(), 0., 0.],
            tree.bending_stress(),
        )?;
    }
    let base = s.terrain.elevation(545., 650.).unwrap();
    row("base", 0, [545., 650., base], zero, s.ground)?;
    for (i, &x) in s.building.displacements().iter().enumerate() {
        row(
            "floor",
            i,
            [545. + x, 650., base + (i + 1) as f64 * 3.5],
            [s.building.velocities()[i], 0., 0.],
            s.building.drifts()[i],
        )?;
    }
    let n = s.air.config().n;
    let h = s.air.config().side / n as f64;
    for (i, c) in s.air.cells().iter().enumerate() {
        if c.cloud > 1e-6 {
            let p = [i % n, i / n % n, i / (n * n)].map(|v| (v as f64 + 0.5) * h);
            row("cloud", i, p, zero, c.cloud)?;
        }
    }
    Ok(())
}

// Limit memory and reject malformed rows before starting a simulation.
fn samples(file: &std::path::Path, width: usize, max_rows: usize) -> Result<Vec<f64>, String> {
    use std::io::Read;
    let mut input = String::new();
    File::open(file)
        .and_then(|f| f.take(1_000_001).read_to_string(&mut input))
        .map_err(|e| format!("{}: {e}", file.display()))?;
    if input.len() > 1_000_000 {
        return Err("site input exceeds 1 MB".into());
    }
    let mut samples = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let row = line.split('#').next().unwrap().trim();
        if row.is_empty() {
            continue;
        }
        let error = || {
            format!(
                "{} line {}: expected {width} finite values per row and at most {max_rows} rows",
                file.display(),
                i + 1
            )
        };
        if row.split(',').count() != width || samples.len() >= width * max_rows {
            return Err(error());
        }
        for item in row.split(',') {
            let x = item.trim().parse::<f64>().map_err(|_| error())?;
            if !x.is_finite() {
                return Err(error());
            }
            samples.push(x);
        }
    }
    if width > 1 && samples.len() != width * max_rows {
        return Err(format!("terrain needs {max_rows} rows"));
    }
    Ok(samples)
}
