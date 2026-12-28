//! Sun, Earth and Moon for one Julian year. Redirect stdout to a CSV file.
use physis_sim::orbit::{DAY, System};
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut solar = System::sun_earth_moon();
    let initial = solar.diagnostics();
    let mut peak = 0.0_f64;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "day,body,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,irradiance_W_m2,equilibrium_K,effective_K,relative_energy_change"
    )?;
    for step in 0..=1461 {
        if step > 0 {
            solar.step(DAY / 4.)?;
        }
        let change = solar.diagnostics().energy / initial.energy - 1.;
        peak = peak.max(change.abs());
        for (i, b) in solar.bodies().iter().enumerate() {
            let [x, y, z] = b.position;
            let [u, v, w] = b.velocity;
            writeln!(
                out,
                "{},{},{x},{y},{z},{u},{v},{w},{},{},{},{change:e}",
                solar.time() / DAY,
                b.name,
                solar.flux(i)?,
                solar.equilibrium_temperature(i)?,
                b.effective_temperature()?
            )?;
        }
    }
    out.flush()?;
    eprintln!("One Julian year, peak relative mechanical energy change {peak:.3e}");
    Ok(())
}
