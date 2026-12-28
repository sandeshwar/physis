//! A small school in a coastal current. Stream CSV to stdout.
use physis_sim::marine::{Fish, Habitat, School};
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fish = (0..48)
        .map(|i| Fish {
            position: [
                3.0 + (i % 8) as f64 * 0.4,
                4.5 + (i / 8) as f64 * 0.4,
                -0.8 + (i % 3) as f64 * 0.12,
            ],
            velocity: [0.75, 0.12, 0.0],
        })
        .collect();
    let mut school = School::new([18., 12.], fish)?;
    let mut csv = BufWriter::new(std::io::stdout().lock());
    writeln!(
        csv,
        "time_s,fish,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,bed_m,surface_m"
    )?;
    let mut checks = 0;
    for frame in 0..=400 {
        let t = frame as f64 * 0.05;
        let sample = |[x, y, z]: [f64; 3]| Habitat {
            bed: (0.6 * (x - 14.)).max(-3.),
            surface: 0.12 * (0.8 * t).sin(),
            current: [
                0.16 * (y * 0.35 + t).cos(),
                0.09 * z,
                0.04 * (t + 0.2 * x).sin(),
            ],
        };
        if frame > 0 {
            checks += school.step(0.05, sample)?.neighbor_checks;
        }
        for (i, f) in school.fish().iter().enumerate() {
            let [x, y, z] = f.position;
            let [u, v, w] = f.velocity;
            let h = sample(f.position);
            writeln!(
                csv,
                "{t},{i},{x},{y},{z},{u},{v},{w},{},{}",
                h.bed, h.surface
            )?;
        }
    }
    csv.flush()?;
    eprintln!(
        "{} fish, 20 seconds, {checks} candidate pair checks",
        school.fish().len()
    );
    Ok(())
}
