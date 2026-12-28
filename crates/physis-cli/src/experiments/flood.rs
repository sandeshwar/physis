use super::Recorder;
use clap::Args;
use physis_sim::flood3d::{Cell, Tank};
use physis_sim::shallow::{Basin, Column};

#[derive(Debug, Args)]
pub(super) struct Flood {
    /// Cells along the 10 m length, with half as many across
    #[arg(long,default_value_t=96,value_parser=clap::value_parser!(u32).range(8..=1024))]
    grid: u32,
    /// Resolve vertical motion in 3D with FLIP/PIC water markers (even grid)
    #[arg(long)]
    volume: bool,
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
            volume,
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
        if volume {
            return self.run_volume(out);
        }
        let nx = grid as usize;
        let ny = nx / 2;
        let mut basin = Basin::from_fn([nx, ny], [10., 5.], |[x, y]| {
            let bed = self.bed(x, y);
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

    fn bed(&self, x: f64, y: f64) -> f64 {
        self.island * (-((x - 6.5).powi(2) + (y - 2.5).powi(2)) / 0.6).exp()
    }

    fn run_volume(&self, out: &mut Recorder) -> Result<String, String> {
        let nx = self.grid as usize;
        if !nx.is_multiple_of(2) {
            return Err("3D flood requires an even grid for cubic cells".into());
        }
        let ny = nx / 2;
        let h = 10. / nx as f64;
        if [self.upstream, self.downstream]
            .iter()
            .any(|&l| l > 0. && l <= 0.5 * h)
        {
            return Err("3D flood cannot resolve a water level at or below half a cell".into());
        }
        let nz = ((2. * self.upstream.max(self.downstream) / h).ceil() as usize).max(4);
        let mut tank = Tank::from_fn([nx, ny, nz], h, |[x, y, z]| {
            let level = if x < 4. {
                self.upstream
            } else {
                self.downstream
            };
            if z < self.bed(x, y) {
                Cell::Solid
            } else if z < level {
                Cell::Water([0.; 3])
            } else {
                Cell::Air
            }
        })?;
        let mut steps = 0;
        let mut iterations = 0;
        let mut divergence: f64 = 0.;
        out.row(format_args!(
            "time_s,particle,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s"
        ))?;
        for f in 0..=self.frames {
            if f != 0 {
                let target = self.duration * (f as f64 / self.frames as f64);
                let stats = tank.step(target - tank.time())?;
                steps += stats.substeps;
                iterations += stats.pressure_iterations;
                divergence = divergence.max(stats.max_divergence);
            }
            if out.enabled() {
                for (i, p) in tank.particles().iter().enumerate() {
                    let [x, y, z] = p.position;
                    let [u, v, w] = p.velocity;
                    out.row(format_args!("{},{i},{x},{y},{z},{u},{v},{w}", tank.time()))?;
                }
            }
        }
        Ok(format!(
            "flood 3D | {nx}x{ny}x{nz} | {} particles | {steps} steps | {} s | mass {:.9} kg | {iterations} pressure iterations | maximum divergence {divergence:.6e} /s",
            tank.particles().len(),
            tank.time(),
            tank.mass()
        ))
    }
}
