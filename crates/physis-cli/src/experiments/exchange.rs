use super::Recorder;
use clap::Args;
use physis_equations::{
    Program,
    coupling::{Evolution, HeatExchange},
};
use std::path::{Path, PathBuf};

#[derive(Debug, Args)]
pub(super) struct Options {
    /// First equation module with an evolving field named temp
    #[arg(long)]
    left: PathBuf,
    /// Second equation module with an evolving field named temp
    #[arg(long)]
    right: PathBuf,
    /// First volumetric heat capacity in J/(m³ K)
    #[arg(long)]
    left_capacity: f64,
    /// Second volumetric heat capacity in J/(m³ K)
    #[arg(long)]
    right_capacity: f64,
    /// Thermal conductance per volume in W/(m³ K)
    #[arg(long)]
    conductance: f64,
    /// Simulated seconds, within both solve horizons
    #[arg(long)]
    duration: f64,
    /// Coupling and output intervals
    #[arg(long,default_value_t=40,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
    /// Exchange heat across the geometric intersection of different grids
    #[arg(long)]
    overlap: bool,
    /// First module resolution when no common override is given
    #[arg(long,requires="overlap",value_parser=clap::value_parser!(u32).range(1..=16384))]
    left_grid: Option<u32>,
    /// Second module resolution when no common override is given
    #[arg(long,requires="overlap",value_parser=clap::value_parser!(u32).range(1..=16384))]
    right_grid: Option<u32>,
    /// Override resolution of both equation modules
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=16384))]
    grid: Option<u32>,
}
fn load(path: &Path, grid: Option<u32>) -> Result<(Program, usize), String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let ast = physis_syntax::parse(&src).map_err(|e| format!("{}: {e:?}", path.display()))?;
    let program = physis_equations::compile(&ast, grid.map(|n| n as usize))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let field = program
        .evolved()
        .find(|&i| program.fields()[i].name == "temp")
        .ok_or_else(|| format!("{} needs an evolving field named temp", path.display()))?;
    Ok((program, field))
}
impl Options {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let (left, i) = load(&self.left, self.grid.or(self.left_grid))?;
        let (right, j) = load(&self.right, self.grid.or(self.right_grid))?;
        if !(self.duration > 0. && self.duration <= left.duration().min(right.duration())) {
            return Err("exchange duration must be positive and within both solve horizons".into());
        }
        let link = HeatExchange {
            left_capacity: self.left_capacity,
            right_capacity: self.right_capacity,
            conductance: self.conductance,
        };
        let overlap = self
            .overlap
            .then(|| link.overlap(&left, &right))
            .transpose()?;
        let mut a = Evolution::new(&left)?;
        let mut b = Evolution::new(&right)?;
        let grid = left.grid();
        let [nx, ny, _] = grid.shape;
        let unit = if grid.dim == 2 { "J/m" } else { "J" };
        let mut transfer = physis_discir::KahanSum::new();
        if overlap.is_some() {
            out.row(format_args!("time_s,side,x_m,y_m,z_m,temperature_K"))?;
        } else {
            out.row(format_args!("time_s,x_m,y_m,z_m,left_K,right_K"))?;
        }
        for frame in 0..=self.frames {
            let t = self.duration * (f64::from(frame) / f64::from(self.frames));
            if frame > 0 {
                transfer.add(if let Some(plan) = &overlap {
                    plan.advance_to(&mut a, "temp", &mut b, "temp", t)?
                } else {
                    link.advance_to(&mut a, "temp", &mut b, "temp", t)?
                });
            }
            if out.enabled() && overlap.is_some() {
                for (side, s, field) in [(0, &a, i), (1, &b, j)] {
                    let grid = s.program().grid();
                    let [nx, ny, _] = grid.shape;
                    for (k, temp) in s.solution().values[field].iter().enumerate() {
                        if s.program().active_mask().is_some_and(|m| !m[k]) {
                            continue;
                        }
                        let pos = |a: usize, i: usize| {
                            grid.origin[a] + (i as f64 + 0.5) * grid.spacing[a]
                        };
                        let z = if grid.dim == 2 {
                            0.
                        } else {
                            pos(2, k / (nx * ny))
                        };
                        out.row(format_args!(
                            "{t},{side},{},{},{z},{temp}",
                            pos(0, k % nx),
                            pos(1, k / nx % ny)
                        ))?;
                    }
                }
            } else if out.enabled() {
                let pos = |k: usize, c: usize| grid.origin[k] + (c as f64 + 0.5) * grid.spacing[k];
                for (k, (l, r)) in a.solution().values[i]
                    .iter()
                    .zip(&b.solution().values[j])
                    .enumerate()
                {
                    if left.active_mask().is_some_and(|m| !m[k])
                        || right.active_mask().is_some_and(|m| !m[k])
                    {
                        continue;
                    }
                    let z = if grid.dim == 2 {
                        0.
                    } else {
                        pos(2, k / (nx * ny))
                    };
                    out.row(format_args!(
                        "{t},{},{},{z},{l},{r}",
                        pos(0, k % nx),
                        pos(1, k / nx % ny)
                    ))?;
                }
            }
        }
        let mean = |s: &Evolution<'_>, field: usize| {
            let count = s.program().active_cells() as f64;
            physis_discir::KahanSum::sum_of(s.solution().values[field].iter().map(|x| x / count))
        };
        let mapping = overlap.map_or_else(String::new, |map| {
            let unit = if grid.dim == 2 { "m²" } else { "m³" };
            format!(
                " | overlap {:.8e} {unit} over {} cell pairs",
                map.volume(),
                map.intersections()
            )
        });
        Ok(format!(
            "exchange | {} coupling intervals | {:.8e} s\nleft mean {:.9} K | right mean {:.9} K | net heat left to right {:.9e} {unit}{mapping}",
            self.frames,
            self.duration,
            mean(&a, i),
            mean(&b, j),
            transfer.value()
        ))
    }
}
