//! Three-dimensional structured, cell-centred grids with a one-cell ghost ring.
//!
//! [`Grid3D`] is the direct extension of [`crate::grid::Grid2D`] to a uniform
//! cubic lattice: `nx * ny * nz` cells of size `dx * dy * dz`, one ghost layer
//! on each of the six sides, and the same cell-centred indexing convention
//! (`i + nx * (j + ny * k)`). A [`Region3D`] is a boolean mask over the
//! interior cells, used to carve a solid body out of a fluid domain; a sphere
//! mask is built in.
//!
//! Distance is in metres, time in seconds, and every geometric quantity is a
//! plain `f64` in SI base units.

use std::fmt;

use crate::grid::{Bc, GridError, validate_storage};

/// Numerical support of a field: cell centres or the three face families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location3D {
    /// Cell centres: `nx * ny * nz` samples.
    Cell,
    /// Faces whose normal is `x`: `(nx + 1) * ny * nz` samples.
    XFace,
    /// Faces whose normal is `y`: `nx * (ny + 1) * nz` samples.
    YFace,
    /// Faces whose normal is `z`: `nx * ny * (nz + 1)` samples.
    ZFace,
}

impl Location3D {
    /// Number of valid samples along each axis for a grid of `nx * ny * nz`.
    pub fn extents(self, nx: usize, ny: usize, nz: usize) -> (usize, usize, usize) {
        match self {
            Location3D::Cell => (nx, ny, nz),
            Location3D::XFace => (nx + 1, ny, nz),
            Location3D::YFace => (nx, ny + 1, nz),
            Location3D::ZFace => (nx, ny, nz + 1),
        }
    }
}

/// Boundary conditions for all six sides of the domain.
///
/// The side names match the 2D [`crate::grid::Bounds`] and add `back`/`front`
/// for the low/high `z` ends. Each side uses the same [`Bc`] rules as 2D:
/// [`Bc::Neumann`] copies the adjacent interior layer, [`Bc::Dirichlet`] puts
/// the wall on the boundary face (cell ghosts are `2w - interior`, face ghosts
/// are `w`), and [`Bc::Periodic`] wraps to the opposite side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds3D {
    /// Boundary at the low `x` end.
    pub left: Bc,
    /// Boundary at the high `x` end.
    pub right: Bc,
    /// Boundary at the low `y` end.
    pub bottom: Bc,
    /// Boundary at the high `y` end.
    pub top: Bc,
    /// Boundary at the low `z` end.
    pub back: Bc,
    /// Boundary at the high `z` end.
    pub front: Bc,
}

impl Bounds3D {
    /// Adiabatic/reflective walls on every side.
    pub fn neumann() -> Self {
        Self {
            left: Bc::Neumann,
            right: Bc::Neumann,
            bottom: Bc::Neumann,
            top: Bc::Neumann,
            back: Bc::Neumann,
            front: Bc::Neumann,
        }
    }

    /// A periodic domain in all three directions.
    pub fn periodic() -> Self {
        Self {
            left: Bc::Periodic,
            right: Bc::Periodic,
            bottom: Bc::Periodic,
            top: Bc::Periodic,
            back: Bc::Periodic,
            front: Bc::Periodic,
        }
    }

    /// The same prescribed value on every side.
    pub fn dirichlet(value: f64) -> Self {
        let wall = Bc::Dirichlet(value);
        Self {
            left: wall,
            right: wall,
            bottom: wall,
            top: wall,
            back: wall,
            front: wall,
        }
    }
}

impl Default for Bounds3D {
    fn default() -> Self {
        Self::neumann()
    }
}

/// A uniform cuboid grid of cells, with the low corner at `(x0, y0, z0)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid3D {
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    x0: f64,
    y0: f64,
    z0: f64,
}

impl Grid3D {
    /// Builds a grid covering `[x0, x1] x [y0, y1] x [z0, z1]`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] when an axis has zero cells, a non-positive or
    /// non-finite extent, or a non-finite origin.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x0: f64,
        y0: f64,
        z0: f64,
        x1: f64,
        y1: f64,
        z1: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Result<Self, GridError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(GridError::Empty);
        }
        validate_storage(&[nx, ny, nz])?;
        if !x0.is_finite() || !y0.is_finite() || !z0.is_finite() {
            return Err(GridError::NonFinite);
        }
        let dx = (x1 - x0) / nx as f64;
        let dy = (y1 - y0) / ny as f64;
        let dz = (z1 - z0) / nz as f64;
        let volume = dx * dy * dz;
        if dx <= 0.0 || dy <= 0.0 || dz <= 0.0 || !volume.is_finite() || volume <= 0.0 {
            return Err(GridError::DegenerateAxis);
        }
        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            x0,
            y0,
            z0,
        })
    }

    /// Keep the parent's exact spacing so adjacent bricks compute identical
    /// shared-face fluxes even when the origin is far from zero.
    pub(crate) fn padded_brick(
        &self,
        [x0, y0, z0]: [f64; 3],
        side: usize,
    ) -> Result<Self, GridError> {
        validate_storage(&[side; 3])?;
        if !x0.is_finite() || !y0.is_finite() || !z0.is_finite() {
            return Err(GridError::NonFinite);
        }
        Ok(Self {
            nx: side,
            ny: side,
            nz: side,
            x0,
            y0,
            z0,
            ..*self
        })
    }

    /// Builds an `n * n * n` grid over `[0, extent]^3`.
    pub fn cube(extent: f64, n: usize) -> Result<Self, GridError> {
        Self::new(0.0, 0.0, 0.0, extent, extent, extent, n, n, n)
    }

    /// Cells along `x`.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Cells along `y`.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Cells along `z`.
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Cell width along `x`.
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// Cell width along `y`.
    pub fn dy(&self) -> f64 {
        self.dy
    }

    /// Cell width along `z`.
    pub fn dz(&self) -> f64 {
        self.dz
    }

    /// Low corner of the domain.
    pub fn origin(&self) -> [f64; 3] {
        [self.x0, self.y0, self.z0]
    }

    /// Total number of interior cells.
    pub fn cell_count(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Cell volume `dx * dy * dz` in m³.
    pub fn volume(&self) -> f64 {
        self.dx * self.dy * self.dz
    }

    /// Area of a face whose normal is `x`, `dy * dz`.
    pub fn face_area_x(&self) -> f64 {
        self.dy * self.dz
    }

    /// Area of a face whose normal is `y`, `dx * dz`.
    pub fn face_area_y(&self) -> f64 {
        self.dx * self.dz
    }

    /// Area of a face whose normal is `z`, `dx * dy`.
    pub fn face_area_z(&self) -> f64 {
        self.dx * self.dy
    }

    /// Centre of interior cell `(i, j, k)`.
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.x0 + (i as f64 + 0.5) * self.dx,
            self.y0 + (j as f64 + 0.5) * self.dy,
            self.z0 + (k as f64 + 0.5) * self.dz,
        ]
    }

    /// Whether `(i, j, k)` addresses an interior cell.
    pub fn contains(&self, i: isize, j: isize, k: isize) -> bool {
        i >= 0
            && j >= 0
            && k >= 0
            && (i as usize) < self.nx
            && (j as usize) < self.ny
            && (k as usize) < self.nz
    }

    /// Row-major flat index of interior cell `(i, j, k)`.
    pub fn flat_index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + self.ny * k)
    }

    /// Iterates over interior cells with `i` fastest and `k` slowest.
    pub fn iter_cells(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let (nx, ny) = (self.nx, self.ny);
        (0..self.nz).flat_map(move |k| (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j, k))))
    }

    /// The six axis neighbours of a cell, in west, east, south, north, back,
    /// front order.
    ///
    /// Indices may fall in the ghost ring; the caller decides whether that is
    /// meaningful (for example, a solid boundary).
    pub fn neighbours(&self, i: isize, j: isize, k: isize) -> [(isize, isize, isize); 6] {
        [
            (i - 1, j, k),
            (i + 1, j, k),
            (i, j - 1, k),
            (i, j + 1, k),
            (i, j, k - 1),
            (i, j, k + 1),
        ]
    }
}

impl fmt::Display for Grid3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Grid3D {}x{}x{} dx={:.4e} dy={:.4e} dz={:.4e}",
            self.nx, self.ny, self.nz, self.dx, self.dy, self.dz
        )
    }
}

/// A boolean mask over the interior cells of a grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region3D {
    nx: usize,
    ny: usize,
    nz: usize,
    mask: Vec<bool>,
}

impl Region3D {
    /// An empty region matching `grid`.
    pub fn empty(grid: &Grid3D) -> Self {
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            nz: grid.nz(),
            mask: vec![false; grid.cell_count()],
        }
    }

    /// Every cell of `grid`.
    pub fn full(grid: &Grid3D) -> Self {
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            nz: grid.nz(),
            mask: vec![true; grid.cell_count()],
        }
    }

    /// A region selected by a predicate on cell centres.
    pub fn from_fn(grid: &Grid3D, mut include: impl FnMut([f64; 3]) -> bool) -> Self {
        let mut mask = vec![false; grid.cell_count()];
        for (i, j, k) in grid.iter_cells() {
            let centre = grid.cell_center(i, j, k);
            mask[grid.flat_index(i, j, k)] = include(centre);
        }
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            nz: grid.nz(),
            mask,
        }
    }

    /// Cells whose centres lie inside a sphere.
    pub fn sphere(grid: &Grid3D, centre: [f64; 3], radius: f64) -> Self {
        let r2 = radius * radius;
        Self::from_fn(grid, |[x, y, z]| {
            let dx = x - centre[0];
            let dy = y - centre[1];
            let dz = z - centre[2];
            dx * dx + dy * dy + dz * dz <= r2
        })
    }

    /// Whether this region was built for `grid`.
    pub fn matches(&self, grid: &Grid3D) -> bool {
        self.nx == grid.nx() && self.ny == grid.ny() && self.nz == grid.nz()
    }

    /// Whether interior cell `(i, j, k)` is selected.
    pub fn contains(&self, i: usize, j: usize, k: usize) -> bool {
        i < self.nx && j < self.ny && k < self.nz && self.mask[i + self.nx * (j + self.ny * k)]
    }

    /// Selects a single cell.
    pub fn insert(&mut self, i: usize, j: usize, k: usize) {
        if i < self.nx && j < self.ny && k < self.nz {
            self.mask[i + self.nx * (j + self.ny * k)] = true;
        }
    }

    /// Clears a single cell.
    pub fn remove(&mut self, i: usize, j: usize, k: usize) {
        if i < self.nx && j < self.ny && k < self.nz {
            self.mask[i + self.nx * (j + self.ny * k)] = false;
        }
    }

    /// Number of selected cells.
    pub fn count(&self) -> usize {
        self.mask.iter().filter(|selected| **selected).count()
    }

    /// Whether no cell is selected.
    pub fn is_empty(&self) -> bool {
        !self.mask.iter().any(|selected| *selected)
    }

    /// Volume of the region in m³.
    pub fn volume(&self, grid: &Grid3D) -> f64 {
        self.count() as f64 * grid.volume()
    }

    /// Iterates over the selected cells.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let (nx, ny) = (self.nx, self.ny);
        self.mask
            .iter()
            .enumerate()
            .filter(|(_, selected)| **selected)
            .map(move |(index, _)| (index % nx, (index / nx) % ny, index / (nx * ny)))
    }

    /// The set of cells not selected.
    pub fn complement(&self) -> Self {
        Self {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            mask: self.mask.iter().map(|selected| !selected).collect(),
        }
    }

    /// Cells selected by either region. The two must share a grid shape.
    pub fn union(&self, other: &Region3D) -> Region3D {
        self.combine(other, |a, b| a || b)
    }

    /// Cells selected by both regions.
    pub fn intersection(&self, other: &Region3D) -> Region3D {
        self.combine(other, |a, b| a && b)
    }

    /// Cells of `self` that are not in `other`.
    pub fn difference(&self, other: &Region3D) -> Region3D {
        self.combine(other, |a, b| a && !b)
    }

    fn combine(&self, other: &Region3D, f: impl Fn(bool, bool) -> bool) -> Region3D {
        assert!(
            self.nx == other.nx && self.ny == other.ny && self.nz == other.nz,
            "regions belong to grids of different shapes"
        );
        Region3D {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            mask: self
                .mask
                .iter()
                .zip(&other.mask)
                .map(|(a, b)| f(*a, *b))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid3D, Region3D};

    #[test]
    fn grid_metrics_follow_uniform_spacing() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 1.0, 0.5, 20, 10, 5).unwrap();
        assert_eq!(grid.nx(), 20);
        assert_eq!(grid.dx(), 0.1);
        assert_eq!(grid.dy(), 0.1);
        assert_eq!(grid.dz(), 0.1);
        assert!((grid.volume() - 1.0e-3).abs() < 1e-18);
        assert!((grid.face_area_x() - 0.01).abs() < 1e-15);
        assert!((grid.face_area_y() - 0.01).abs() < 1e-15);
        assert!((grid.face_area_z() - 0.01).abs() < 1e-15);
        assert_eq!(grid.cell_center(0, 0, 0), [0.05, 0.05, 0.05]);
        assert_eq!(grid.cell_count(), 1000);
        assert_eq!(grid.flat_index(2, 3, 4), 2 + 20 * (3 + 10 * 4));
    }

    #[test]
    fn grid_rejects_degenerate_input() {
        assert!(Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0, 4, 4).is_err());
        assert!(Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 4, 4, 4).is_err());
        assert!(Grid3D::new(f64::NAN, 0.0, 0.0, 1.0, 1.0, 1.0, 4, 4, 4).is_err());
    }

    #[test]
    fn neighbours_include_the_ghost_ring() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        assert_eq!(
            grid.neighbours(0, 0, 0),
            [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1)
            ]
        );
        assert_eq!(
            grid.neighbours(3, 3, 3),
            [
                (2, 3, 3),
                (4, 3, 3),
                (3, 2, 3),
                (3, 4, 3),
                (3, 3, 2),
                (3, 3, 4)
            ]
        );
    }

    #[test]
    fn sphere_region_approximates_the_analytic_volume() {
        let grid = Grid3D::cube(2.0, 100).unwrap();
        let ball = Region3D::sphere(&grid, [1.0, 1.0, 1.0], 0.05);
        let fluid = ball.complement();
        assert_eq!(ball.count() + fluid.count(), grid.cell_count());
        assert!(ball.count() > 0);
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.05_f64.powi(3);
        // A 2 cm cell approximates the sphere volume within 30 %.
        assert!((ball.volume(&grid) - exact).abs() < 0.3 * exact);
        assert!(ball.intersection(&fluid).is_empty());
        assert_eq!(ball.union(&fluid), Region3D::full(&grid));
        assert!(ball.difference(&Region3D::full(&grid)).is_empty());
    }

    #[test]
    fn one_cell_slab_mask_matches_the_disk() {
        let slab = Grid3D::new(0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 100, 100, 1).unwrap();
        let ball = Region3D::sphere(&slab, [1.0, 1.0, 1.0], 0.05);
        // 16 cells is exactly the 2D hot-sphere reference count.
        assert_eq!(ball.count(), 16);
    }
}
