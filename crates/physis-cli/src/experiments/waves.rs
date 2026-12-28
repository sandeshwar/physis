use super::Recorder;
use clap::Args;
use physis_gpu::{Device, WaveStepper};
use physis_sim::acoustics::{Wall, Wave};

#[derive(Debug, Args)]
pub(super) struct Waves {
    /// Width in cells
    #[arg(long,default_value_t=96,value_parser=clap::value_parser!(u32).range(16..=1024))]
    grid: u32,
    /// Propagate sound in 3D (up to 128³)
    #[arg(long, conflicts_with = "optical")]
    volume: bool,
    /// 2D light diffraction in vacuum with a zero-field screen
    #[arg(long, conflicts_with = "speed")]
    optical: bool,
    /// Sound speed in m/s (default 343)
    #[arg(long)]
    speed: Option<f64>,
    /// Domain width in metres
    #[arg(long, default_value_t = 1.0)]
    length: f64,
    /// Leave out the screen with two openings
    #[arg(long)]
    clear: bool,
    /// Number of solver steps
    #[arg(long,default_value_t=140,value_parser=clap::value_parser!(u32).range(1..=100000))]
    steps: u32,
    /// Record one sample every this many steps and at the end
    #[arg(long,default_value_t=10,value_parser=clap::value_parser!(u32).range(1..=100000))]
    stride: u32,
}

impl Waves {
    pub(super) fn run(
        &self,
        out: &mut Recorder,
        device: Option<&Device>,
    ) -> Result<String, String> {
        let n = self.grid as usize;
        if self.volume && n > 128 {
            return Err("3D acoustics requires grid <= 128".into());
        }
        let shape = [n, n, if self.volume { n } else { 1 }];
        let speed = if self.optical {
            physis_sim::em::C
        } else {
            self.speed.unwrap_or(343.)
        };
        let dx = self.length / n as f64;
        let dt = 0.5 * dx / speed;
        let wall = if self.optical {
            Wall::Zero
        } else {
            Wall::Rigid
        };
        let coord = |i: usize| (i as f64 + 0.5) / n as f64;
        let mut wave = Wave::new(shape, dx, speed, dt, wall, |[i, j, k]| {
            let x = coord(i) - 0.22;
            let y = coord(j) - 0.5;
            let z = if self.volume { coord(k) - 0.5 } else { 0. };
            if !self.clear && i == n * 2 / 5 && (y.abs() - 0.125).abs() > 0.05 {
                return None;
            }
            Some(if self.optical {
                (-0.5 * ((x / 0.064).powi(2) + (y / 0.23).powi(2))).exp()
                    * (std::f64::consts::TAU * 6. * x).cos()
            } else {
                (-0.5 * (x * x + y * y + z * z) / 0.045_f64.powi(2)).exp()
            })
        })?;
        let mut gpu = device
            .map(|d| {
                WaveStepper::new(
                    d,
                    shape,
                    [wave.values(), wave.previous()],
                    wave.active(),
                    wave.courant(),
                    wall == Wall::Rigid,
                )
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let field = if self.optical {
            "electric_V_m"
        } else {
            "pressure_Pa"
        };
        out.row(format_args!("time_s,x_m,y_m,z_m,active,{field}"))?;
        let mut step = 0;
        loop {
            let snapshot = gpu
                .as_ref()
                .filter(|_| step != 0)
                .map(WaveStepper::read)
                .transpose()
                .map_err(|e| e.to_string())?;
            let values = snapshot.as_deref().unwrap_or_else(|| wave.values());
            let time = dt * f64::from(step);
            if out.enabled() {
                for (i, x) in values.iter().enumerate() {
                    let pos = |j: usize| (j as f64 + 0.5) * dx;
                    out.row(format_args!(
                        "{time},{},{},{},{},{x}",
                        pos(i % n),
                        pos(i / n % n),
                        pos(i / (n * n)),
                        u8::from(wave.active()[i])
                    ))?;
                }
            }
            if step == self.steps {
                let peak = values.iter().fold(0_f64, |m, x| m.max(x.abs()));
                return Ok(format!(
                    "acoustics | {field} | {shape:?} cells | {step} steps | {time:.8e} s\nspeed {speed:.6e} m/s | peak amplitude {peak:.8e}"
                ));
            }
            let mut batch = self.steps - step;
            if out.enabled() {
                batch = batch.min(self.stride);
            }
            match &mut gpu {
                Some(s) => s.advance(batch).map_err(|e| e.to_string())?,
                None => wave.advance(batch)?,
            }
            step += batch;
        }
    }
}
