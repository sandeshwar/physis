//! On-demand 3D zoom: patches on `physis_space` bricks, flux feedback and
//! retirement.
//!
//! The 3D analogue of [`crate::zoom`]. A [`Model3`] supplies the periodic
//! effective tensors; [`Model3::zoom`] spawns a fine cube for each demanded
//! coarse cell, drives it with the local affine macro model, aggregates the
//! volume-averaged flux back into the cell's diagonal tensor, and retires the
//! patch once its sub-grid gradient is small.
//!
//! The unsteady 3D runtime ([`crate::runtime`] analogue) is deferred; this is
//! the steady exchange and its honest report.

use std::collections::BTreeMap;

use physis_space::{Cell3, Key3, Space3, TILE_SIDE_3D};

use crate::coarse3d::{Model3, ModelError3};
use crate::field3d::FineField3D;
use crate::grid::Edge;
use crate::grid3d::{Sides3, Solution3, SolveError3, Steady3, east_flux3, north_flux3, top_flux3};
use crate::tensor3d::{Tensor3, max_abs_diff3, max_abs3};

/// Tuning for a 3D zoom session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoomConfig3 {
    /// Fine cells per coarse cell side; must be `8 << level`.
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

impl Default for ZoomConfig3 {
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

/// A fine cubic patch living on one `physis_space` 3D tile.
#[derive(Debug, Clone)]
pub struct Patch3 {
    level: u8,
    side: usize,
    key: Key3,
    h: f64,
    k: Vec<f64>,
    tensors: Vec<Tensor3>,
    solution: Space3,
}

impl Patch3 {
    /// Spawns the patch covering coarse cell `(ci, cj, ck)`.
    fn spawn(
        fine: &FineField3D,
        ci: usize,
        cj: usize,
        ck: usize,
        ratio: usize,
        h: f64,
    ) -> Result<Self, ModelError3> {
        let level = level_for3(ratio).ok_or(ModelError3::UnsupportedRatio(ratio))?;
        let block = fine
            .block(ci * ratio, cj * ratio, ck * ratio, ratio, ratio, ratio)
            .ok_or(ModelError3::Shape {
                fine: (fine.nx(), fine.ny(), fine.nz()),
                ratio,
            })?;
        let mut space = Space3::new(level + 1).map_err(ModelError3::Space)?;
        let key = space.alloc(level, [0, 0, 0]).map_err(ModelError3::Space)?;
        Ok(Self {
            level,
            side: ratio,
            key,
            h,
            tensors: block
                .values()
                .iter()
                .map(|&v| crate::tensor3d::isotropic3(v))
                .collect(),
            k: block.values().to_vec(),
            solution: space,
        })
    }

    /// Cells per patch side.
    pub fn side(&self) -> usize {
        self.side
    }

    /// Hierarchy level of the backing brick.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Brick key inside the patch's private space.
    pub fn key(&self) -> Key3 {
        self.key
    }

    /// Fine solution value at a patch-local cell.
    pub fn value(&self, px: usize, py: usize, pz: usize) -> f64 {
        self.solution
            .get(Cell3::new(px as i64, py as i64, pz as i64))
            .unwrap_or(0.0)
    }

    /// Solves the patch with Dirichlet walls
    /// `[west, east, south, north, bottom, top]`.
    fn solve(&mut self, walls: &[Vec<f64>; 6]) -> Result<Vec<f64>, ModelError3> {
        let values = solve_with_tensors3(self.side, self.h, &self.tensors, walls)
            .map_err(ModelError3::Solve)?;
        let side = self.side;
        for pz in 0..side {
            for py in 0..side {
                for px in 0..side {
                    self.solution.set(
                        Cell3::new(px as i64, py as i64, pz as i64),
                        values[(pz * side + py) * side + px],
                    );
                }
            }
        }
        Ok(values)
    }

    /// Mean outward flux on `[west, east, south, north, bottom, top]`.
    fn boundary_flux(&self, walls: [&[f64]; 6]) -> [f64; 6] {
        let side = self.side;
        let last = side - 1;
        let mut west = 0.0;
        let mut east = 0.0;
        let mut south = 0.0;
        let mut north = 0.0;
        let mut bottom = 0.0;
        let mut top = 0.0;
        for pz in 0..side {
            for py in 0..side {
                let p = pz * side + py;
                let k_west = self.k[(pz * side + py) * side];
                west += 2.0 * k_west * (self.value(0, py, pz) - walls[0][p]) / self.h;
                let k_east = self.k[(pz * side + py) * side + last];
                east += 2.0 * k_east * (self.value(last, py, pz) - walls[1][p]) / self.h;
            }
        }
        for pz in 0..side {
            for px in 0..side {
                let p = pz * side + px;
                let k_south = self.k[(pz * side) * side + px];
                south += 2.0 * k_south * (self.value(px, 0, pz) - walls[2][p]) / self.h;
                let k_north = self.k[(pz * side + last) * side + px];
                north += 2.0 * k_north * (self.value(px, last, pz) - walls[3][p]) / self.h;
            }
        }
        for py in 0..side {
            for px in 0..side {
                let p = py * side + px;
                let k_bottom = self.k[py * side + px];
                bottom += 2.0 * k_bottom * (self.value(px, py, 0) - walls[4][p]) / self.h;
                let k_top = self.k[(last * side + py) * side + px];
                top += 2.0 * k_top * (self.value(px, py, last) - walls[5][p]) / self.h;
            }
        }
        let n = (side * side) as f64;
        [
            west / n,
            east / n,
            south / n,
            north / n,
            bottom / n,
            top / n,
        ]
    }

    /// Volume-averaged fine flux and gradient under the given walls.
    fn mean_response(&self, walls: &[Vec<f64>; 6]) -> ([f64; 3], [f64; 3]) {
        let side = self.side;
        let k = |px: usize, py: usize, pz: usize| self.k[(pz * side + py) * side + px];
        let u = |px: usize, py: usize, pz: usize| self.value(px, py, pz);
        let mut flux = [0.0; 3];
        let mut grad = [0.0; 3];
        for pz in 0..side {
            for py in 0..side {
                for px in 0..side {
                    let here = k(px, py, pz);
                    let (east, dx_east) = if px + 1 < side {
                        let d = (u(px + 1, py, pz) - u(px, py, pz)) / self.h;
                        (crate::grid3d::harmonic(here, k(px + 1, py, pz)) * d, d)
                    } else {
                        let d = 2.0 * (walls[1][pz * side + py] - u(px, py, pz)) / self.h;
                        (here * d, d)
                    };
                    let (west, dx_west) = if px > 0 {
                        let d = (u(px, py, pz) - u(px - 1, py, pz)) / self.h;
                        (crate::grid3d::harmonic(here, k(px - 1, py, pz)) * d, d)
                    } else {
                        let d = 2.0 * (u(px, py, pz) - walls[0][pz * side + py]) / self.h;
                        (here * d, d)
                    };
                    let (north, dy_north) = if py + 1 < side {
                        let d = (u(px, py + 1, pz) - u(px, py, pz)) / self.h;
                        (crate::grid3d::harmonic(here, k(px, py + 1, pz)) * d, d)
                    } else {
                        let d = 2.0 * (walls[3][pz * side + px] - u(px, py, pz)) / self.h;
                        (here * d, d)
                    };
                    let (south, dy_south) = if py > 0 {
                        let d = (u(px, py, pz) - u(px, py - 1, pz)) / self.h;
                        (crate::grid3d::harmonic(here, k(px, py - 1, pz)) * d, d)
                    } else {
                        let d = 2.0 * (u(px, py, pz) - walls[2][pz * side + px]) / self.h;
                        (here * d, d)
                    };
                    let (top, dz_top) = if pz + 1 < side {
                        let d = (u(px, py, pz + 1) - u(px, py, pz)) / self.h;
                        (crate::grid3d::harmonic(here, k(px, py, pz + 1)) * d, d)
                    } else {
                        let d = 2.0 * (walls[5][py * side + px] - u(px, py, pz)) / self.h;
                        (here * d, d)
                    };
                    let (bottom, dz_bottom) = if pz > 0 {
                        let d = (u(px, py, pz) - u(px, py, pz - 1)) / self.h;
                        (crate::grid3d::harmonic(here, k(px, py, pz - 1)) * d, d)
                    } else {
                        let d = 2.0 * (u(px, py, pz) - walls[4][py * side + px]) / self.h;
                        (here * d, d)
                    };
                    flux[0] += 0.5 * (east + west);
                    flux[1] += 0.5 * (north + south);
                    flux[2] += 0.5 * (top + bottom);
                    grad[0] += 0.5 * (dx_east + dx_west);
                    grad[1] += 0.5 * (dy_north + dy_south);
                    grad[2] += 0.5 * (dz_top + dz_bottom);
                }
            }
        }
        let n = (side * side * side) as f64;
        (
            [flux[0] / n, flux[1] / n, flux[2] / n],
            [grad[0] / n, grad[1] / n, grad[2] / n],
        )
    }

    /// Sub-grid structure in units of one macro cell width.
    fn subgrid_gradient(&self, true_field: &[f64], homogeneous: &[f64], g: [f64; 3]) -> f64 {
        let scale = g[0].abs().max(g[1].abs()).max(g[2].abs());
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
fn solve_with_tensors3(
    side: usize,
    h: f64,
    tensors: &[Tensor3],
    walls: &[Vec<f64>; 6],
) -> Result<Vec<f64>, SolveError3> {
    let sides = Sides3 {
        west: Edge::Wall(walls[0].clone()),
        east: Edge::Wall(walls[1].clone()),
        south: Edge::Wall(walls[2].clone()),
        north: Edge::Wall(walls[3].clone()),
        bottom: Edge::Wall(walls[4].clone()),
        top: Edge::Wall(walls[5].clone()),
    };
    Steady3::new(side, side, side, h, tensors, sides)
        .solve()
        .map(|solved| solved.values().to_vec())
}

/// The hierarchy level whose brick side equals `ratio`.
pub fn level_for3(ratio: usize) -> Option<u8> {
    (0..=physis_space::MAX_LEVEL_3D).find(|&level| TILE_SIDE_3D << level == ratio as i64)
}

/// Per-cell record of one 3D zoom session.
#[derive(Debug, Clone, PartialEq)]
pub struct CellZoom3 {
    /// Coarse cell.
    pub cell: (usize, usize, usize),
    /// Patch solves performed for this cell.
    pub zoom_steps: usize,
    /// Whether the patch retired to its effective coefficient.
    pub retired: bool,
    /// Final sub-grid gradient, in macro cell widths.
    pub subgrid_gradient: f64,
    /// Change of the aggregated boundary flux over the last coupling round.
    pub continuity: f64,
    /// Part of the patch's normal flux a diagonal coarse tensor cannot
    /// reproduce.
    pub flux_mismatch: f64,
    /// Coarse tensor in force at the end.
    pub tensor: Tensor3,
    last_fluxes: Option<[f64; 6]>,
}

/// Outcome of a 3D zoom session.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoomReport3 {
    /// Coarse solution with the final tensors.
    pub solution: Solution3,
    /// Final per-cell tensors (the ones `solution` was produced with).
    pub tensors: Vec<Tensor3>,
    /// Per-cell records, in demand order.
    pub cells: Vec<CellZoom3>,
    /// Alternating rounds executed.
    pub rounds: usize,
    /// Patch solves over the whole session.
    pub zoom_steps: usize,
    /// Worst relative flux mismatch among cells that stayed zoomed.
    pub flux_continuity: f64,
    /// Whether the exchange met `tolerance`.
    pub converged: bool,
}

impl Model3 {
    fn check_index(&self, cell: (usize, usize, usize)) -> Result<usize, ModelError3> {
        if cell.0 >= self.coarse.0 || cell.1 >= self.coarse.1 || cell.2 >= self.coarse.2 {
            return Err(ModelError3::CellOutOfRange {
                cell,
                coarse: self.coarse,
            });
        }
        Ok(self.index(cell))
    }

    /// Runs a steady 3D zoom session on the cells the observer demands.
    pub fn zoom(
        &self,
        cfg: &ZoomConfig3,
        demand: &[(usize, usize, usize)],
    ) -> Result<ZoomReport3, ModelError3> {
        if !(cfg.relaxation > 0.0 && cfg.relaxation <= 1.0) {
            return Err(ModelError3::BadConfig);
        }
        if cfg.ratio != self.ratio {
            return Err(ModelError3::BadConfig);
        }
        if level_for3(self.ratio).is_none() {
            return Err(ModelError3::UnsupportedRatio(self.ratio));
        }
        let h = 1.0 / self.fine.nx() as f64;
        let mut tensors = self.base.clone();
        let mut patches: BTreeMap<usize, Patch3> = BTreeMap::new();
        let mut cells: BTreeMap<usize, CellZoom3> = BTreeMap::new();
        for &cell in demand {
            let idx = self.check_index(cell)?;
            if patches.contains_key(&idx) {
                continue;
            }
            let patch = Patch3::spawn(&self.fine, cell.0, cell.1, cell.2, self.ratio, h)?;
            patches.insert(idx, patch);
            cells.insert(
                idx,
                CellZoom3 {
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
            let mut fits: Vec<(usize, Tensor3)> = Vec::new();
            for (&idx, patch) in patches.iter_mut() {
                let cell = cells[&idx].cell;
                let walls = self.patch_walls(&current, cell, patch.side(), h);
                let true_field = patch.solve(&walls)?;
                zoom_steps += 1;
                let record = cells.get_mut(&idx).expect("record exists");
                record.zoom_steps += 1;
                let g = current.gradient(cell.0, cell.1, cell.2);
                let homogeneous = solve_with_tensors3(
                    patch.side(),
                    h,
                    &vec![tensors[idx]; patch.side() * patch.side() * patch.side()],
                    &walls,
                )
                .map_err(ModelError3::Solve)?;
                let subgrid = patch.subgrid_gradient(&true_field, &homogeneous, g);
                record.subgrid_gradient = subgrid;
                if subgrid < cfg.gradient_tol {
                    retire.push(idx);
                    continue;
                }
                let fluxes = patch.boundary_flux([
                    &walls[0], &walls[1], &walls[2], &walls[3], &walls[4], &walls[5],
                ]);
                let predicted = [
                    east_flux3(&tensors[idx], g),
                    -east_flux3(&tensors[idx], g),
                    north_flux3(&tensors[idx], g),
                    -north_flux3(&tensors[idx], g),
                    top_flux3(&tensors[idx], g),
                    -top_flux3(&tensors[idx], g),
                ];
                let scale = fluxes
                    .iter()
                    .chain(predicted.iter())
                    .fold(0.0_f64, |acc, f| acc.max(f.abs()))
                    .max(f64::MIN_POSITIVE);
                let mismatch = (0..6)
                    .map(|s| (fluxes[s] - predicted[s]).abs())
                    .fold(0.0_f64, f64::max)
                    / scale;
                record.flux_mismatch = mismatch;
                let scale_flux = fluxes
                    .iter()
                    .fold(0.0_f64, |acc, f| acc.max(f.abs()))
                    .max(f64::MIN_POSITIVE);
                let jump = match record.last_fluxes {
                    Some(previous) => (0..6)
                        .map(|s| (fluxes[s] - previous[s]).abs())
                        .fold(0.0_f64, f64::max),
                    None => mismatch,
                };
                record.continuity = jump / scale_flux;
                record.last_fluxes = Some(fluxes);
                let (volume, mean_grad) = patch.mean_response(&walls);
                let mut fitted = tensors[idx];
                let grad_scale = mean_grad[0]
                    .abs()
                    .max(mean_grad[1].abs())
                    .max(mean_grad[2].abs());
                for (axis, row) in fitted.iter_mut().enumerate() {
                    if mean_grad[axis].abs() > 1e-6 * grad_scale {
                        row[axis] = volume[axis] / mean_grad[axis];
                    }
                }
                fitted[0][1] = 0.0;
                fitted[0][2] = 0.0;
                fitted[1][0] = 0.0;
                fitted[1][2] = 0.0;
                fitted[2][0] = 0.0;
                fitted[2][1] = 0.0;
                let cell_bounds = self.bounds[idx];
                for (axis, row) in fitted.iter_mut().enumerate() {
                    row[axis] = row[axis].clamp(cell_bounds.harmonic, cell_bounds.arithmetic);
                }
                let delta = max_abs_diff3(&fitted, &tensors[idx])
                    / max_abs3(&tensors[idx]).max(f64::MIN_POSITIVE);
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
                tensors[idx] = blend3(&tensors[idx], &fitted, cfg.relaxation);
            }
        }

        let flux_continuity = cells
            .values()
            .filter(|record| !record.retired)
            .map(|record| record.continuity)
            .fold(0.0_f64, f64::max);
        let mut records: Vec<CellZoom3> = cells.into_values().collect();
        for record in &mut records {
            record.tensor = tensors[self.index(record.cell)];
        }
        Ok(ZoomReport3 {
            solution,
            tensors,
            cells: records,
            rounds,
            zoom_steps,
            flux_continuity,
            converged,
        })
    }

    /// Dirichlet walls for the patch of `cell`, from the affine macro model.
    fn patch_walls(
        &self,
        macro_field: &Solution3,
        cell: (usize, usize, usize),
        side: usize,
        h: f64,
    ) -> [Vec<f64>; 6] {
        let ratio = self.ratio;
        let x0 = (cell.0 * ratio) as f64 * h;
        let y0 = (cell.1 * ratio) as f64 * h;
        let z0 = (cell.2 * ratio) as f64 * h;
        let width = ratio as f64 * h;
        let centre = [x0 + 0.5 * width, y0 + 0.5 * width, z0 + 0.5 * width];
        let u_c = macro_field.at(cell.0, cell.1, cell.2);
        let g = macro_field.gradient(cell.0, cell.1, cell.2);
        let model = |x: f64, y: f64, z: f64| {
            u_c + g[0] * (x - centre[0]) + g[1] * (y - centre[1]) + g[2] * (z - centre[2])
        };
        let face = side * side;
        let mut west = Vec::with_capacity(face);
        let mut east = Vec::with_capacity(face);
        let mut south = Vec::with_capacity(face);
        let mut north = Vec::with_capacity(face);
        let mut bottom = Vec::with_capacity(face);
        let mut top = Vec::with_capacity(face);
        for k in 0..side {
            for j in 0..side {
                let y = y0 + (j as f64 + 0.5) * h;
                let z = z0 + (k as f64 + 0.5) * h;
                west.push(model(x0, y, z));
                east.push(model(x0 + width, y, z));
            }
        }
        for k in 0..side {
            for i in 0..side {
                let x = x0 + (i as f64 + 0.5) * h;
                let z = z0 + (k as f64 + 0.5) * h;
                south.push(model(x, y0, z));
                north.push(model(x, y0 + width, z));
            }
        }
        for j in 0..side {
            for i in 0..side {
                let x = x0 + (i as f64 + 0.5) * h;
                let y = y0 + (j as f64 + 0.5) * h;
                bottom.push(model(x, y, z0));
                top.push(model(x, y, z0 + width));
            }
        }
        [west, east, south, north, bottom, top]
    }
}

fn blend3(old: &Tensor3, new: &Tensor3, relaxation: f64) -> Tensor3 {
    let mut out = *old;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = old[i][j] + relaxation * (new[i][j] - old[i][j]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_response_3d_matches_exact_series_laminate() {
        let side = 8;
        let h = 1.0 / side as f64;
        let mut values = vec![0.0; side * side * side];
        for k in 0..side {
            for j in 0..side {
                for i in 0..side {
                    values[(k * side + j) * side + i] = if i % 2 == 0 { 100.0 } else { 1.0 };
                }
            }
        }
        let fine = FineField3D::new(side, side, side, values).unwrap();
        let mut patch = Patch3::spawn(&fine, 0, 0, 0, side, h).unwrap();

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
        let mut face_x = Vec::with_capacity(side * side);
        for _ in 0..side {
            face_x.extend_from_slice(&profile);
        }
        let walls = [
            vec![0.0; side * side],
            vec![1.0; side * side],
            face_x.clone(),
            face_x.clone(),
            face_x.clone(),
            face_x,
        ];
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
        assert!(flux[1].abs() < 1e-10 && flux[2].abs() < 1e-10);
        assert!(grad[1].abs() < 1e-10 && grad[2].abs() < 1e-10);
    }
}
