use super::Recorder;
use clap::Args;
use physis_sim::electrothermal::{Conductor, Material};

#[derive(Debug, Args)]
pub(super) struct Options {
    /// Cells per axis. A slice has one cell through the thickness
    #[arg(long,default_value_t=16,value_parser=clap::value_parser!(u32).range(2..=64))]
    grid: u32,
    /// Resolve the full 3D conductor
    #[arg(long)]
    volume: bool,
    /// Cube side in metres, including the thickness of a slice
    #[arg(long, default_value_t = 0.01)]
    length: f64,
    /// Potential on the left electrode in volts. The right side is grounded
    #[arg(long, default_value_t = 1., allow_negative_numbers = true)]
    volts: f64,
    /// Initial background and reference temperature in K
    #[arg(long, default_value_t = 300.)]
    temperature: f64,
    /// Peak excess temperature of a central Gaussian hot spot in K
    #[arg(long, default_value_t = 0.)]
    hotspot: f64,
    /// Electrical conductivity at reference temperature in S/m
    #[arg(long, default_value_t = 1000.)]
    conductivity: f64,
    /// Fractional change in resistivity per K
    #[arg(long, default_value_t = 0.004, allow_negative_numbers = true)]
    coefficient: f64,
    /// Thermal conductivity in W/(m K)
    #[arg(long, default_value_t = 10.)]
    thermal: f64,
    /// Volumetric heat capacity in J/(m³ K)
    #[arg(long, default_value_t = 2e6)]
    capacity: f64,
    /// Duration in seconds
    #[arg(long, default_value_t = 2.)]
    duration: f64,
    /// Number of output intervals
    #[arg(long,default_value_t=20,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
}

impl Options {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let n = self.grid as usize;
        let shape = [n, n, if self.volume { n } else { 1 }];
        let material = Material {
            conductivity: self.conductivity,
            coefficient: self.coefficient,
            reference: self.temperature,
            thermal: self.thermal,
            capacity: self.capacity,
        };
        if !self.hotspot.is_finite()
            || self.hotspot < 0.
            || self.thermal < 0.
            || self.temperature <= 0.
        {
            return Err("expected nonnegative hot spot and nonnegative thermal conductivity and positive temperature".into());
        }
        let mut solid = Conductor::new(shape, [self.length; 3], self.volts, |index| {
            let mut r2 = 0.;
            for (i, n) in index.into_iter().zip(shape) {
                r2 += ((i as f64 + 0.5) / n as f64 - 0.5).powi(2);
            }
            (
                material,
                self.temperature + self.hotspot * (-32. * r2).exp(),
            )
        })?;
        let initial = solid.current();
        let mut steps = 0;
        out.row(format_args!(
            "time_s,x_m,y_m,z_m,temperature_K,potential_V,heating_W_m3"
        ))?;
        for i in 0..=self.frames {
            if i > 0 {
                steps += solid.step(self.duration / f64::from(self.frames))?;
            }
            if out.enabled() {
                let pos = |j: usize, k: usize| self.length * (j as f64 + 0.5) / k as f64;
                for (j, ((t, p), h)) in solid
                    .temperatures()
                    .iter()
                    .zip(solid.potentials())
                    .zip(solid.heating())
                    .enumerate()
                {
                    out.row(format_args!(
                        "{},{},{},{},{t},{p},{h}",
                        solid.time(),
                        pos(j % n, n),
                        pos(j / n % n, n),
                        pos(j / (n * n), shape[2])
                    ))?;
                }
            }
        }
        let peak = solid
            .temperatures()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(format!(
            "electrothermal | {shape:?} cells | {steps} steps | {:.6} s\ncurrent {initial:.8e} -> {:.8e} A | power {:.8e} W | peak temperature {peak:.8} K\nheat supplied {:.8e} J | energy change {:.8e} J | balance error {:.4e} J",
            solid.time(),
            solid.current(),
            solid.power(),
            solid.heat(),
            solid.energy_change(),
            solid.energy_change() - solid.heat()
        ))
    }
}
