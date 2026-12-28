use super::Recorder;
use clap::Args;
use physis_sim::shallow::{Basin, Column};

#[derive(Debug, Args)]
pub(super) struct Flood {
    /// Cells along the 10 m length, with half as many across
    #[arg(long,default_value_t=96,value_parser=clap::value_parser!(u32).range(8..=1024))]
    grid: u32,
    /// Initial reservoir depth (m)
    #[arg(long, default_value_t = 1.)]
    upstream: f64,
    /// Initial water level downstream (m) relative to the flat bed
    #[arg(long, default_value_t = 0.)]
    downstream: f64,
    /// Height (m) of an optional downstream Gaussian island
    #[arg(long, default_value_t = 0.)]
    island: f64,
    #[arg(long, default_value_t = 0.6)]
    duration: f64,
    #[arg(long,default_value_t=12,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
}
impl Flood {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let Self {
            grid,
            upstream,
            downstream,
            island,
            duration,
            frames,
        } = *self;
        if ![upstream, downstream, island, duration]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.)
            || duration == 0.
        {
            return Err("need nonnegative levels and island height and positive duration".into());
        }
        let nx = grid as usize;
        let ny = nx / 2;
        let mut basin = Basin::from_fn([nx, ny], [10., 5.], |[x, y]| {
            let bed = island * (-((x - 6.5).powi(2) + (y - 2.5).powi(2)) / 0.6).exp();
            let level = if x < 4. { upstream } else { downstream };
            Column {
                bed,
                depth: (level - bed).max(0.),
                velocity: [0.; 2],
            }
        })?;
        let initial = basin.volume();
        let mut steps = 0;
        out.row(format_args!("time_s,x_m,y_m,bed_m,depth_m,vx_m_s,vy_m_s"))?;
        for f in 0..=frames {
            if f != 0 {
                let target = duration * (f as f64 / frames as f64);
                steps += basin.step(target - basin.time())?;
            }
            if out.enabled() {
                for (i, c) in basin.columns().enumerate() {
                    let x = ((i % nx) as f64 + 0.5) * 10. / nx as f64;
                    let y = ((i / nx) as f64 + 0.5) * 5. / ny as f64;
                    let [u, v] = c.velocity;
                    out.row(format_args!(
                        "{},{x},{y},{},{},{u},{v}",
                        basin.time(),
                        c.bed,
                        c.depth
                    ))?;
                }
            }
        }
        let volume = basin.volume();
        let max_depth = basin.columns().map(|c| c.depth).fold(0., f64::max);
        Ok(format!(
            "flood | {nx}x{ny} | {steps} steps | {duration} s | volume {volume:.9} m³ | drift {:.6e} m³ | maximum depth {max_depth:.8} m",
            volume - initial
        ))
    }
}
