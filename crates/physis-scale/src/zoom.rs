//! On-demand zoom: a coarse cell spawns a fine patch, its aggregated flux is
//! fed back, and it retires into its effective coefficient.
//!
//! Blueprint §7.2 asks for the macro law to run cheap and for the runtime to
//! zoom down only where an event or observer demands finer truth. This module
//! is that mechanism for steady diffusion:
//!
//! - A [`Model`] holds a fine field, its coarse grid (each coarse cell covers
//!   `ratio x ratio` fine cells) and the periodic effective tensor of every
//!   cell, computed by [`crate::cell::upscale`].
//! - A [`Patch`] spawns on one `physis_space` tile (`8 << level` cells, so
//!   ratio 8 uses level 0 and ratio 16 level 1) and solves the *true* `k(x)`
//!   with Dirichlet walls taken from the cell's local affine macro model.
//! - The macro state is the coarse solution with the current per-cell tensors.
//!   The patch's volume-averaged flux and gradient are aggregated back into the
//!   cell tensor; the coarse problem is re-solved; the loop repeats until the
//!   cell tensors stop moving.
//! - A patch whose sub-grid gradient falls below
//!   [`ZoomConfig::gradient_tol`] retires: the cell reverts to its periodic
//!   effective tensor and leaves the zoom set. This is the "collapse back into
//!   an effective constitutive law" half of §7.2.
//!
//! Two numbers are reported because they answer different questions.
//! `flux_continuity` is the change of the aggregated boundary flux over the
//! last coupling round: the flux jump across the patch boundary once the
//! exchange has settled. `CellZoom::flux_mismatch` is the part of the patch's
//! *boundary* flux that a diagonal coarse tensor cannot reproduce, i.e. how much
//! flux a heterogeneous block concentrates at its edges relative to its volume
//! average. Collapsing the two into one number would hide a coupling that
//! stopped doing anything.

use std::collections::BTreeMap;

use physis_space::{Cell, Key, Space, SpaceError, TILE_SIDE};

use crate::cell::{UpscaleError, upscale};
use crate::field::FineField;
use crate::grid::{Edge, Sides, Solution, SolveError, Steady, east_flux, north_flux};
use crate::tensor::{Bounds, Tensor, isotropic, max_abs, max_abs_diff};

/// Tuning for a zoom session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoomConfig {
    /// Fine cells per coarse cell side; must be `8 << level` with a level the
    /// space hierarchy supports (8, 16, 32 or 64).
    pub ratio: usize,
    /// Retire a patch when its sub-grid gradient, in units of one macro cell
    /// width, falls below this.
    pub gradient_tol: f64,
    /// Maximum alternating rounds before giving up.
    pub max_rounds: usize,
    /// Relative tensor change at which the exchange is considered converged.
    pub tolerance: f64,
    /// Under-relaxation on the fitted tensor, in `(0, 1]`.
    pub relaxation: f64,
}

impl Default for ZoomConfig {
    fn default() -> Self {
        Self {
            ratio: 8,
            gradient_tol: 1e-2,
            max_rounds: 200,
            tolerance: 1e-12,
            relaxation: 0.5,
        }
    }
}

/// Why a zoom session could not be set up or run.
#[derive(Debug, Clone, PartialEq)]
pub enum ZoomError {
    /// The fine field does not factor into `ratio` blocks.
    Shape {
        fine: (usize, usize),
        ratio: usize,
    },
    /// The model is defined on the unit square only.
    NotSquare((usize, usize)),
    /// The ratio does not correspond to a single space tile.
    UnsupportedRatio(usize),
    /// A cell index is outside the coarse grid.
    CellOutOfRange {
        cell: (usize, usize),
        coarse: (usize, usize),
    },
    /// Periodicity in `relaxation` or `ratio`.
    BadConfig,
    Upscale(UpscaleError),
    Solve(SolveError),
    Space(SpaceError),
}

impl std::fmt::Display for ZoomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape { fine, ratio } => write!(
                f,
                "fine field {:?} does not split into {ratio} x {ratio} blocks",
                fine
            ),
            Self::UnsupportedRatio(ratio) => write!(
                f,
                "ratio {ratio} is not one physis-space tile (8, 16, 32 or 64)"
            ),
            Self::NotSquare(fine) => write!(
                f,
                "fine field {fine:?} is not square; the model is posed on the unit square"
            ),
            Self::CellOutOfRange { cell, coarse } => {
                write!(f, "coarse cell {:?} is outside the {:?} grid", cell, coarse)
            }
            Self::BadConfig => write!(f, "zoom relaxation must lie in (0, 1]"),
            Self::Upscale(err) => write!(f, "upscaling failed: {err}"),
            Self::Solve(err) => write!(f, "coarse solve failed: {err}"),
            Self::Space(err) => write!(f, "patch tile allocation failed: {err}"),
        }
    }
}

impl std::error::Error for ZoomError {}

/// A fine patch living on one `physis_space` tile.
#[derive(Debug, Clone)]
pub struct Patch {
    level: u8,
    side: usize,
    key: Key,
    h: f64,
    k: Vec<f64>,
    tensors: Vec<Tensor>,
    solution: Space,
}

impl Patch {
    /// Spawns the patch covering coarse cell `(ci, cj)`.
    fn spawn(
        fine: &FineField,
        ci: usize,
        cj: usize,
        ratio: usize,
        h: f64,
    ) -> Result<Self, ZoomError> {
        let level = level_for(ratio).ok_or(ZoomError::UnsupportedRatio(ratio))?;
        let block = fine
            .block(ci * ratio, cj * ratio, ratio, ratio)
            .ok_or(ZoomError::Shape {
                fine: (fine.nx(), fine.ny()),
                ratio,
            })?;
        let mut space = Space::new(level + 1).map_err(ZoomError::Space)?;
        let key = space.alloc(level, [0, 0]).map_err(ZoomError::Space)?;
        Ok(Self {
            level,
            side: ratio,
            key,
            h,
            tensors: block.values().iter().map(|&v| isotropic(v)).collect(),
            k: block.values().to_vec(),
            solution: space,
        })
    }

    /// Cells per patch side.
    pub fn side(&self) -> usize {
        self.side
    }

    /// Hierarchy level of the backing tile.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Tile key inside the patch's private space.
    pub fn key(&self) -> Key {
        self.key
    }

    /// Fine solution value at a patch-local cell.
    pub fn value(&self, px: usize, py: usize) -> f64 {
        self.solution
            .get(Cell::new(px as i64, py as i64))
            .unwrap_or(0.0)
    }

    /// Solves the patch with Dirichlet walls `[west, east, south, north]`.
    fn solve(&mut self, walls: &[Vec<f64>; 4]) -> Result<Vec<f64>, ZoomError> {
        let values = solve_with_tensors(self.side, self.h, &self.tensors, walls)
            .map_err(ZoomError::Solve)?;
        for py in 0..self.side {
            for px in 0..self.side {
                self.solution
                    .set(Cell::new(px as i64, py as i64), values[py * self.side + px]);
            }
        }
        Ok(values)
    }

    /// Mean outward flux on `[west, east, south, north]` from the patch state.
    ///
    /// The convention is the physical `F = -K grad u`, so the east face carries
    /// `2 k (u_P - u_wall) / h` and a rising field contributes negatively.
    fn boundary_flux(&self, walls: [&[f64]; 4]) -> [f64; 4] {
        let side = self.side;
        let last = side - 1;
        let mut west = 0.0;
        let mut east = 0.0;
        let mut south = 0.0;
        let mut north = 0.0;
        for (p, &wall_west) in walls[0].iter().enumerate().take(side) {
            let k_west = self.k[p * side];
            west += 2.0 * k_west * (self.value(0, p) - wall_west) / self.h;
            let k_east = self.k[p * side + last];
            east += 2.0 * k_east * (self.value(last, p) - walls[1][p]) / self.h;
            let k_south = self.k[p];
            south += 2.0 * k_south * (self.value(p, 0) - walls[2][p]) / self.h;
            let k_north = self.k[last * side + p];
            north += 2.0 * k_north * (self.value(p, last) - walls[3][p]) / self.h;
        }
        let n = side as f64;
        [west / n, east / n, south / n, north / n]
    }

    /// Volume-averaged fine flux and gradient under the given walls.
    ///
    /// Both averages use the conservative face scheme the patch solves with, so
    /// `flux / gradient` is the transmissibility-weighted mean conductivity of
    /// the block: the same definition the periodic cell problem uses, and
    /// bounded by the block's own values. Normalising by the patch's mean
    /// gradient (not the macro one) is what keeps the estimator honest -- the
    /// block's interior gradient is not the macro gradient.
    fn mean_response(&self, walls: &[Vec<f64>; 4]) -> ([f64; 2], [f64; 2]) {
        let side = self.side;
        let k = |px: usize, py: usize| self.k[py * side + px];
        let u = |px: usize, py: usize| self.value(px, py);
        let mut flux = [0.0; 2];
        let mut grad = [0.0; 2];
        for py in 0..side {
            for px in 0..side {
                let (east, dx_east) = if px + 1 < side {
                    let d = (u(px + 1, py) - u(px, py)) / self.h;
                    (crate::grid::harmonic(k(px, py), k(px + 1, py)) * d, d)
                } else {
                    let d = 2.0 * (walls[1][py] - u(px, py)) / self.h;
                    (k(px, py) * d, d)
                };
                let (west, dx_west) = if px > 0 {
                    let d = (u(px, py) - u(px - 1, py)) / self.h;
                    (crate::grid::harmonic(k(px, py), k(px - 1, py)) * d, d)
                } else {
                    let d = 2.0 * (u(px, py) - walls[0][py]) / self.h;
                    (k(px, py) * d, d)
                };
                let (north, dy_north) = if py + 1 < side {
                    let d = (u(px, py + 1) - u(px, py)) / self.h;
                    (crate::grid::harmonic(k(px, py), k(px, py + 1)) * d, d)
                } else {
                    let d = 2.0 * (walls[3][px] - u(px, py)) / self.h;
                    (k(px, py) * d, d)
                };
                let (south, dy_south) = if py > 0 {
                    let d = (u(px, py) - u(px, py - 1)) / self.h;
                    (crate::grid::harmonic(k(px, py), k(px, py - 1)) * d, d)
                } else {
                    let d = 2.0 * (u(px, py) - walls[2][px]) / self.h;
                    (k(px, py) * d, d)
                };
                flux[0] += 0.5 * (east + west);
                flux[1] += 0.5 * (north + south);
                grad[0] += 0.5 * (dx_east + dx_west);
                grad[1] += 0.5 * (dy_north + dy_south);
            }
        }
        let n = (side * side) as f64;
        ([flux[0] / n, flux[1] / n], [grad[0] / n, grad[1] / n])
    }

    /// Sub-grid structure: how far the true-k patch departs from what the
    /// effective coefficient predicts under the *same* walls, in units of one
    /// macro cell width. Macro curvature cancels because both solves share the
    /// boundary data, so a homogeneous block measures zero and retires.
    fn subgrid_gradient(&self, true_field: &[f64], homogeneous: &[f64], g: [f64; 2]) -> f64 {
        let scale = g[0].abs().max(g[1].abs());
        if scale <= 1e-12 {
            return 0.0;
        }
        let worst = true_field
            .iter()
            .zip(homogeneous)
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        worst / (self.h * scale)
    }
}

/// Solves a patch of `side` cells with the given tensors and Dirichlet walls.
fn solve_with_tensors(
    side: usize,
    h: f64,
    tensors: &[Tensor],
    walls: &[Vec<f64>; 4],
) -> Result<Vec<f64>, SolveError> {
    let sides = Sides {
        west: Edge::Wall(walls[0].clone()),
        east: Edge::Wall(walls[1].clone()),
        south: Edge::Wall(walls[2].clone()),
        north: Edge::Wall(walls[3].clone()),
    };
    Steady::new(side, side, h, tensors, sides)
        .solve()
        .map(|solved| solved.values().to_vec())
}

/// The hierarchy level whose tile side equals `ratio`.
pub fn level_for(ratio: usize) -> Option<u8> {
    (0..=physis_space::MAX_LEVEL).find(|&level| TILE_SIDE << level == ratio as i64)
}

/// Per-cell record of one zoom session.
#[derive(Debug, Clone, PartialEq)]
pub struct CellZoom {
    /// Coarse cell.
    pub cell: (usize, usize),
    /// Patch solves performed for this cell.
    pub zoom_steps: usize,
    /// Whether the patch retired to its effective coefficient.
    pub retired: bool,
    /// Final sub-grid gradient, in macro cell widths.
    pub subgrid_gradient: f64,
    /// Change of the aggregated boundary flux over the last coupling round,
    /// relative to the flux scale. This is the flux jump across the patch
    /// boundary once the exchange has settled.
    pub continuity: f64,
    /// Part of the patch's normal flux that a diagonal coarse tensor cannot
    /// reproduce (the patch response is not exactly representable by a 2x2
    /// symmetric law). Reported, not asserted to zero.
    pub flux_mismatch: f64,
    /// Coarse tensor in force at the end.
    pub tensor: Tensor,
    last_fluxes: Option<[f64; 4]>,
}

/// Outcome of a zoom session.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoomReport {
    /// Coarse solution with the final tensors.
    pub solution: Solution,
    /// Final per-cell tensors (the ones `solution` was produced with).
    pub tensors: Vec<Tensor>,
    /// Per-cell records, in demand order.
    pub cells: Vec<CellZoom>,
    /// Alternating rounds executed.
    pub rounds: usize,
    /// Patch solves over the whole session.
    pub zoom_steps: usize,
    /// Worst relative flux mismatch among cells that stayed zoomed.
    pub flux_continuity: f64,
    /// Whether the exchange met `tolerance`.
    pub converged: bool,
}

/// A fine field, its coarse partition and the periodic effective baseline.
#[derive(Debug, Clone)]
pub struct Model {
    fine: FineField,
    ratio: usize,
    coarse: (usize, usize),
    base: Vec<Tensor>,
    bounds: Vec<Bounds>,
}

impl Model {
    /// Upscales every `ratio x ratio` block of `fine`.
    pub fn new(fine: FineField, ratio: usize) -> Result<Self, ZoomError> {
        let (nx, ny) = (fine.nx(), fine.ny());
        if nx != ny {
            return Err(ZoomError::NotSquare((nx, ny)));
        }
        if ratio == 0 || nx % ratio != 0 || ny % ratio != 0 {
            return Err(ZoomError::Shape {
                fine: (nx, ny),
                ratio,
            });
        }
        let coarse = (nx / ratio, ny / ratio);
        let mut base = Vec::with_capacity(coarse.0 * coarse.1);
        let mut bounds = Vec::with_capacity(coarse.0 * coarse.1);
        for cj in 0..coarse.1 {
            for ci in 0..coarse.0 {
                let block =
                    fine.block(ci * ratio, cj * ratio, ratio, ratio)
                        .ok_or(ZoomError::Shape {
                            fine: (nx, ny),
                            ratio,
                        })?;
                let up = upscale(&block).map_err(ZoomError::Upscale)?;
                bounds.push(Bounds::of(&block));
                base.push(up.tensor);
            }
        }
        Ok(Self {
            fine,
            ratio,
            coarse,
            base,
            bounds,
        })
    }

    pub fn fine(&self) -> &FineField {
        &self.fine
    }

    pub fn coarse_shape(&self) -> (usize, usize) {
        self.coarse
    }

    pub fn ratio(&self) -> usize {
        self.ratio
    }

    /// Periodic effective tensors, the coarse-only model.
    pub fn effective_tensors(&self) -> &[Tensor] {
        &self.base
    }

    /// Honest bounds of every coarse cell's block.
    pub fn bounds(&self) -> &[Bounds] {
        &self.bounds
    }

    fn index(&self, cell: (usize, usize)) -> Result<usize, ZoomError> {
        let (ci, cj) = cell;
        if ci >= self.coarse.0 || cj >= self.coarse.1 {
            return Err(ZoomError::CellOutOfRange {
                cell,
                coarse: self.coarse,
            });
        }
        Ok(cj * self.coarse.0 + ci)
    }

    /// Solves the coarse model: `u = 0` on the west wall, `u = 1` on the east
    /// wall, insulated top and bottom.
    pub fn solve(&self, tensors: &[Tensor]) -> Result<Solution, ZoomError> {
        self.solve_with(tensors, Edge::Dirichlet(0.0), Edge::Dirichlet(1.0))
    }

    /// Solves with explicit west and east sides.
    pub fn solve_with(
        &self,
        tensors: &[Tensor],
        west: Edge,
        east: Edge,
    ) -> Result<Solution, ZoomError> {
        let h = 1.0 / self.coarse.0 as f64;
        Steady::new(
            self.coarse.0,
            self.coarse.1,
            h,
            tensors,
            Sides {
                west,
                east,
                ..Sides::default()
            },
        )
        .solve()
        .map_err(ZoomError::Solve)
    }

    /// The coarse-only solution with the periodic effective tensors.
    pub fn coarse_only(&self) -> Result<Solution, ZoomError> {
        self.solve(&self.base)
    }

    /// Runs a zoom session on the cells the observer demands.
    pub fn zoom(
        &self,
        cfg: &ZoomConfig,
        demand: &[(usize, usize)],
    ) -> Result<ZoomReport, ZoomError> {
        if !(cfg.relaxation > 0.0 && cfg.relaxation <= 1.0) {
            return Err(ZoomError::BadConfig);
        }
        if cfg.ratio != self.ratio {
            return Err(ZoomError::BadConfig);
        }
        if level_for(self.ratio).is_none() {
            return Err(ZoomError::UnsupportedRatio(self.ratio));
        }
        let h = 1.0 / self.fine.nx() as f64;
        let mut tensors = self.base.clone();
        let mut patches: BTreeMap<usize, Patch> = BTreeMap::new();
        let mut cells: BTreeMap<usize, CellZoom> = BTreeMap::new();
        for &cell in demand {
            let idx = self.index(cell)?;
            if patches.contains_key(&idx) {
                continue;
            }
            let patch = Patch::spawn(&self.fine, cell.0, cell.1, self.ratio, h)?;
            patches.insert(idx, patch);
            cells.insert(
                idx,
                CellZoom {
                    cell,
                    zoom_steps: 0,
                    retired: false,
                    subgrid_gradient: f64::INFINITY,
                    continuity: f64::INFINITY,
                    flux_mismatch: f64::INFINITY,
                    tensor: tensors[idx],
                    last_fluxes: None,
                },
            );
        }

        let mut rounds = 0;
        let mut zoom_steps = 0;
        let (solution, converged);
        loop {
            rounds += 1;
            let current = self.solve(&tensors)?;
            let mut max_delta: f64 = 0.0;
            let mut retire: Vec<usize> = Vec::new();
            let mut fits: Vec<(usize, Tensor)> = Vec::new();
            for (&idx, patch) in patches.iter_mut() {
                let cell = cells[&idx].cell;
                let walls = self.patch_walls(&current, cell, patch.side(), h);
                let true_field = patch.solve(&walls)?;
                zoom_steps += 1;
                let record = cells.get_mut(&idx).expect("record exists");
                record.zoom_steps += 1;
                let g = current.gradient(cell.0, cell.1);
                let homogeneous = solve_with_tensors(
                    patch.side(),
                    h,
                    &vec![tensors[idx]; patch.side() * patch.side()],
                    &walls,
                )
                .map_err(ZoomError::Solve)?;
                let subgrid = patch.subgrid_gradient(&true_field, &homogeneous, g);
                record.subgrid_gradient = subgrid;
                if subgrid < cfg.gradient_tol {
                    retire.push(idx);
                    continue;
                }
                let fluxes = patch.boundary_flux([&walls[0], &walls[1], &walls[2], &walls[3]]);
                // Outward flux of the physical convention F = -K grad u:
                // west/south point along -x/-y, east/north along +x/+y.
                let predicted = [
                    east_flux(&tensors[idx], g),
                    -east_flux(&tensors[idx], g),
                    north_flux(&tensors[idx], g),
                    -north_flux(&tensors[idx], g),
                ];
                let scale = fluxes
                    .iter()
                    .chain(predicted.iter())
                    .fold(0.0_f64, |acc, f| acc.max(f.abs()))
                    .max(f64::MIN_POSITIVE);
                let mismatch = (0..4)
                    .map(|s| (fluxes[s] - predicted[s]).abs())
                    .fold(0.0_f64, f64::max)
                    / scale;
                record.flux_mismatch = mismatch;
                let scale_flux = fluxes
                    .iter()
                    .fold(0.0_f64, |acc, f| acc.max(f.abs()))
                    .max(f64::MIN_POSITIVE);
                let jump = match record.last_fluxes {
                    Some(previous) => (0..4)
                        .map(|s| (fluxes[s] - previous[s]).abs())
                        .fold(0.0_f64, f64::max),
                    None => mismatch,
                };
                record.continuity = jump / scale_flux;
                record.last_fluxes = Some(fluxes);
                let (volume, mean_grad) = patch.mean_response(&walls);
                let mut fitted = tensors[idx];
                let grad_scale = mean_grad[0].abs().max(mean_grad[1].abs());
                if mean_grad[0].abs() > 1e-6 * grad_scale {
                    fitted[0][0] = volume[0] / mean_grad[0];
                }
                if mean_grad[1].abs() > 1e-6 * grad_scale {
                    fitted[1][1] = volume[1] / mean_grad[1];
                }
                // The coarse lattice is diagonal: the solver consumes the
                // normal components of each tensor, so the zoom fits those.
                fitted[0][1] = 0.0;
                fitted[1][0] = 0.0;
                // Clamp to the cell's honest bounds. A patch response outside
                // them would be a modelling bug, and an unclamped fit can drive
                // the coarse operator indefinite.
                let cell_bounds = self.bounds[idx];
                for (axis, row) in fitted.iter_mut().enumerate() {
                    row[axis] = row[axis].clamp(cell_bounds.harmonic, cell_bounds.arithmetic);
                }
                let delta = max_abs_diff(&fitted, &tensors[idx])
                    / max_abs(&tensors[idx]).max(f64::MIN_POSITIVE);
                max_delta = max_delta.max(delta);
                fits.push((idx, fitted));
            }

            if !retire.is_empty() {
                for idx in retire {
                    tensors[idx] = self.base[idx];
                    patches.remove(&idx);
                    let record = cells.get_mut(&idx).expect("record exists");
                    record.retired = true;
                    record.tensor = self.base[idx];
                }
                continue;
            }
            let done = max_delta < cfg.tolerance;
            if done || rounds >= cfg.max_rounds {
                solution = current;
                converged = done;
                break;
            }
            for (idx, fitted) in fits {
                tensors[idx] = blend(&tensors[idx], &fitted, cfg.relaxation);
            }
        }

        let flux_continuity = cells
            .values()
            .filter(|record| !record.retired)
            .map(|record| record.continuity)
            .fold(0.0_f64, f64::max);
        let mut records: Vec<CellZoom> = cells.into_values().collect();
        for record in &mut records {
            record.tensor = tensors[self.index(record.cell)?];
        }
        Ok(ZoomReport {
            solution,
            tensors,
            cells: records,
            rounds,
            zoom_steps,
            flux_continuity,
            converged,
        })
    }

    /// Dirichlet walls for the patch of `cell`, taken from the affine macro
    /// model `u_c + grad . (x - x_c)`.
    ///
    /// Driving the patch with the local affine model, rather than a bilinear
    /// interpolation of the coarse cells, keeps the macro curvature out of the
    /// cell problem. The patch then answers the question upscaling asks -- what
    /// uniform gradient does this block respond to -- and the fitted tensor is a
    /// genuine material property instead of an artefact of where the cell sits.
    fn patch_walls(
        &self,
        macro_field: &Solution,
        cell: (usize, usize),
        side: usize,
        h: f64,
    ) -> [Vec<f64>; 4] {
        let ratio = self.ratio;
        let x0 = (cell.0 * ratio) as f64 * h;
        let y0 = (cell.1 * ratio) as f64 * h;
        let width = ratio as f64 * h;
        let centre = [x0 + 0.5 * width, y0 + 0.5 * width];
        let u_c = macro_field.at(cell.0, cell.1);
        let g = macro_field.gradient(cell.0, cell.1);
        let model = |x: f64, y: f64| u_c + g[0] * (x - centre[0]) + g[1] * (y - centre[1]);
        let mut west = Vec::with_capacity(side);
        let mut east = Vec::with_capacity(side);
        let mut south = Vec::with_capacity(side);
        let mut north = Vec::with_capacity(side);
        for p in 0..side {
            let offset = (p as f64 + 0.5) * h;
            west.push(model(x0, y0 + offset));
            east.push(model(x0 + width, y0 + offset));
            south.push(model(x0 + offset, y0));
            north.push(model(x0 + offset, y0 + width));
        }
        [west, east, south, north]
    }
}

fn blend(old: &Tensor, new: &Tensor, relaxation: f64) -> Tensor {
    let mut out = *old;
    for i in 0..2 {
        for j in 0..2 {
            out[i][j] = old[i][j] + relaxation * (new[i][j] - old[i][j]);
        }
    }
    out
}

/// Relative L2 error of a coarse field sampled against a fine reference, using
/// cell averages of the fine solution over each coarse cell.
pub fn relative_l2(coarse: &Solution, fine: &Solution, ratio: usize) -> f64 {
    let (nx, ny) = (coarse.nx(), coarse.ny());
    let mut num = 0.0;
    let mut den = 0.0;
    let mut mean = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            mean += fine.mean_block(i * ratio, j * ratio, ratio, ratio);
        }
    }
    mean /= (nx * ny) as f64;
    for j in 0..ny {
        for i in 0..nx {
            let reference = fine.mean_block(i * ratio, j * ratio, ratio, ratio);
            let d = coarse.at(i, j) - reference;
            num += d * d;
            let dm = reference - mean;
            den += dm * dm;
        }
    }
    (num / den).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_response_matches_exact_series_laminate() {
        let side = 8;
        let h = 1.0 / side as f64;
        let mut values = vec![0.0; side * side];
        for j in 0..side {
            for i in 0..side {
                values[j * side + i] = if i % 2 == 0 { 100.0 } else { 1.0 };
            }
        }
        let fine = FineField::new(side, side, values).unwrap();
        let mut patch = Patch::spawn(&fine, 0, 0, side, h).unwrap();

        let total_r: f64 = (0..side)
            .map(|i| h / if i % 2 == 0 { 100.0 } else { 1.0 })
            .sum();
        let flux_exact = 1.0 / total_r;
        let mut profile = Vec::with_capacity(side);
        let mut prefix = 0.0;
        for i in 0..side {
            let ki = if i % 2 == 0 { 100.0 } else { 1.0 };
            profile.push(flux_exact * (prefix + 0.5 * h / ki));
            prefix += h / ki;
        }
        let walls = [vec![0.0; side], vec![1.0; side], profile.clone(), profile];
        patch.solve(&walls).unwrap();
        let (flux, grad) = patch.mean_response(&walls);
        assert!(
            (grad[0] - 1.0).abs() < 1e-10,
            "mean x-gradient {:.12} != 1.0",
            grad[0]
        );
        assert!(
            (flux[0] - flux_exact).abs() / flux_exact < 1e-10,
            "mean x-flux {:.12} != {flux_exact:.12}",
            flux[0]
        );
        let fitted = flux[0] / grad[0];
        let harmonic = 200.0 / 101.0;
        assert!(
            (fitted - harmonic).abs() / harmonic < 1e-10,
            "fitted Kxx {fitted:.12} != {harmonic:.12}"
        );
        assert!(flux[1].abs() < 1e-10 && grad[1].abs() < 1e-10);
    }
}
