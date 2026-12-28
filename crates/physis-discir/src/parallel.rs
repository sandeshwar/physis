//! Parallel uniform diffusion of a cell-centred [Scalar2D]. A rank owns
//! contiguous rows for the entire run. It exchanges one halo row with
//! each neighbour at each explicit stage, including the Heun predictor.
//! See `docs/parallel.md` for the process protocol and scaling test.

use crate::{Bc, Location, Scalar2D, TimeScheme};
use std::{io, path::Path, process::Command, sync::mpsc, thread, time::Duration};

mod process;
#[doc(hidden)]
pub use process::worker_main;

/// Processes use the trusted `physis-diffusion` executable from this build.
#[derive(Clone, Copy)]
pub enum Backend<'a> {
    Threads,
    Processes(&'a Path),
    /// Call a trusted launcher once per zero-based rank. The runtime appends
    /// worker arguments and owns stdin/stdout. Stderr inherits from the
    /// coordinator. Use a direct executable or a launcher like ssh with no
    /// PTY, banner or interactive prompts. Timeout bounds the entire job.
    Launched {
        command: &'a dyn Fn(usize) -> Command,
        timeout: Duration,
    },
}

/// Uniform diffusivity in m²/s and time step in seconds. Each axis may
/// either wrap periodically or have two insulated walls.
#[derive(Clone, Copy, Debug)]
pub struct Diffusion {
    pub diffusivity: f64,
    pub dt: f64,
    pub time: TimeScheme,
}

#[derive(Clone, Copy)]
struct Slab {
    width: usize,
    rows: usize,
    steps: u32,
    ax: f64,
    ay: f64,
    periodic_x: bool,
    reflect_bottom: bool,
    reflect_top: bool,
    heun: bool,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn periodic(low: Bc, high: Bc) -> io::Result<bool> {
    match (low, high) {
        (Bc::Periodic, Bc::Periodic) => Ok(true),
        (Bc::Neumann, Bc::Neumann) => Ok(false),
        _ => Err(invalid(
            "parallel diffusion needs paired periodic or insulated walls on each axis",
        )),
    }
}

impl Diffusion {
    /// Advance `steps` full Euler or Heun steps. `workers` must be in
    /// 1..=min(256, grid.ny()). The input stays unchanged on failure.
    pub fn run(
        &self,
        state: &Scalar2D,
        steps: u32,
        workers: usize,
        backend: Backend<'_>,
    ) -> io::Result<Scalar2D> {
        let grid = state.grid();
        let width = grid.nx();
        let height = grid.ny();
        if state.location() != Location::Cell || !(1..=height.min(256)).contains(&workers) {
            return Err(invalid("need cell samples and 1..=min(256, ny) workers"));
        }
        let ax = self.diffusivity * self.dt / grid.dx().powi(2);
        let ay = self.diffusivity * self.dt / grid.dy().powi(2);
        if ![self.diffusivity, self.dt, ax, ay]
            .into_iter()
            .all(|x| x > 0. && x.is_normal())
            || ax + ay > 0.5
        {
            return Err(invalid(
                "positive finite dt and diffusivity required with alpha*dt*(1/dx²+1/dy²) <= 0.5",
            ));
        }
        let b = state.bounds();
        let periodic_x = periodic(b.left, b.right)?;
        let periodic_y = periodic(b.bottom, b.top)?;
        let slabs: Vec<_> = (0..workers)
            .map(|i| Slab {
                width,
                rows: height / workers + usize::from(i < height % workers),
                steps,
                ax,
                ay,
                periodic_x,
                reflect_bottom: !periodic_y && i == 0,
                reflect_top: !periodic_y && i + 1 == workers,
                heun: self.time == TimeScheme::Heun,
            })
            .collect();
        let mut offset = 0;
        let inputs = slabs.iter().map(|&slab| {
            let end = offset + slab.rows;
            let mut cells = Vec::with_capacity(slab.rows * width);
            for j in offset..end {
                for i in 0..width {
                    let v = state.value(i as isize, j as isize);
                    if !v.is_finite() {
                        return Err(invalid("diffusion needs finite samples"));
                    }
                    cells.push(v);
                }
            }
            offset = end;
            Ok((slab, cells))
        });
        let results = match backend {
            Backend::Threads => threaded(inputs.collect::<io::Result<Vec<_>>>()?)?,
            Backend::Processes(path) => {
                process::distributed(inputs, &|_| Command::new(path), None)?
            }
            Backend::Launched { command, timeout } => {
                process::distributed(inputs, command, Some(timeout))?
            }
        };
        let mut out = state.clone();
        let mut j = 0;
        for cells in results {
            for row in cells.chunks_exact(width) {
                for (i, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(invalid("non-finite parallel diffusion result"));
                    }
                    out.set_value(i, j, v);
                }
                j += 1;
            }
        }
        out.apply_boundary();
        Ok(out)
    }
}

impl Slab {
    fn solve(
        self,
        mut cells: Vec<f64>,
        mut exchange: impl FnMut(&mut Vec<f64>, &mut Vec<f64>) -> io::Result<()>,
    ) -> io::Result<Vec<f64>> {
        let n = self.width;
        let mut low = vec![0.; n];
        let mut high = vec![0.; n];
        let mut scratch = vec![0.; cells.len()];
        let mut stage = |src: &[f64], dst: &mut [f64], average: bool| -> io::Result<()> {
            let first = &src[..n];
            let last = &src[src.len() - n..];
            low.copy_from_slice(first);
            high.copy_from_slice(last);
            exchange(&mut low, &mut high)?;
            let bottom = if self.reflect_bottom { first } else { &low };
            let top = if self.reflect_top { last } else { &high };
            for (j, out) in dst.chunks_exact_mut(n).enumerate() {
                let start = j * n;
                let center = &src[start..start + n];
                let south = if j == 0 {
                    bottom
                } else {
                    &src[start - n..start]
                };
                let north = if j + 1 == self.rows {
                    top
                } else {
                    &src[start + n..start + 2 * n]
                };
                self.row(out, center, south, north, average);
            }
            Ok(())
        };
        for _ in 0..self.steps {
            stage(&cells, &mut scratch, false)?;
            if self.heun {
                stage(&scratch, &mut cells, true)?;
            } else {
                std::mem::swap(&mut cells, &mut scratch);
            }
        }
        Ok(cells)
    }

    fn row(self, out: &mut [f64], c: &[f64], south: &[f64], north: &[f64], average: bool) {
        let n = c.len();
        let last = n - 1;
        let update = |x: usize, left: f64, right: f64, old: f64| {
            let v = c[x];
            let next = v
                + self.ax * ((left - v) + (right - v))
                + self.ay * ((south[x] - v) + (north[x] - v));
            if average {
                old * 0.5 + next * 0.5
            } else {
                next
            }
        };
        let west = c[if self.periodic_x { last } else { 0 }];
        let east = c[if self.periodic_x { 0 } else { last }];
        out[0] = update(0, west, c[last.min(1)], out[0]);
        if last > 0 {
            for i in 1..last {
                out[i] = update(i, c[i - 1], c[i + 1], out[i]);
            }
            out[last] = update(last, c[last - 1], east, out[last]);
        }
    }
}

// A pair of bounded rings, one per direction. Move each row buffer to its
// neighbour and reuse the incoming allocation on the next stage.
fn threaded(mut inputs: Vec<(Slab, Vec<f64>)>) -> io::Result<Vec<Vec<f64>>> {
    let n = inputs.len();
    if n == 1 {
        let (slab, cells) = inputs.pop().unwrap();
        return Ok(vec![slab.solve(cells, |a, b| {
            std::mem::swap(a, b);
            Ok(())
        })?]);
    }
    thread::scope(|scope| {
        let (mut to_low, from_high): (Vec<_>, Vec<_>) =
            (0..n).map(|_| mpsc::sync_channel(1)).unzip();
        let (mut to_high, from_low): (Vec<_>, Vec<_>) =
            (0..n).map(|_| mpsc::sync_channel(1)).unzip();
        to_low.rotate_right(1);
        to_high.rotate_left(1);
        let links = to_low
            .into_iter()
            .zip(to_high)
            .zip(from_low.into_iter().zip(from_high));
        let mut tasks = Vec::with_capacity(n);
        for ((slab, cells), ((down, up), (bottom, top))) in inputs.into_iter().zip(links) {
            tasks.push(thread::Builder::new().spawn_scoped(scope, move || {
                let lost = |_| io::Error::other("diffusion neighbour failed");
                slab.solve(cells, |low, high| {
                    down.send(std::mem::take(low)).map_err(lost)?;
                    up.send(std::mem::take(high)).map_err(lost)?;
                    *low = bottom
                        .recv()
                        .map_err(|_| io::Error::other("diffusion neighbour failed"))?;
                    *high = top
                        .recv()
                        .map_err(|_| io::Error::other("diffusion neighbour failed"))?;
                    Ok(())
                })
            })?);
        }
        tasks
            .into_iter()
            .map(|t| {
                t.join()
                    .map_err(|_| io::Error::other("diffusion worker panicked"))?
            })
            .collect()
    })
}
