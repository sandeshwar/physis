//! Two-dimensional structured, cell-centred grids with a one-cell ghost ring.
//!
//! [`Grid2D`] describes a uniform rectangular lattice of cells. Values live at
//! either cell centres or on the faces between them ([`Location`]). Every
//! physical field is stored with one ghost layer on each side so that finite
//! volume stencils never need special cases at the domain edge; the ghost
//! values are filled from a [`Bounds`] description.
//!
//! A [`Region`] is a boolean mask over the interior cells. It is how a solid
//! body sitting inside a fluid domain is represented: the mask selects the
//! body cells and its complement is the fluid.

use std::fmt;

/// Numerical support of a field: cell centres or the two face families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// Cell centres: `nx * ny` samples.
    Cell,
    /// Faces whose normal is `x`: `(nx + 1) * ny` samples.
    XFace,
    /// Faces whose normal is `y`: `nx * (ny + 1)` samples.
    YFace,
}

impl Location {
    /// Number of valid samples along each axis for a grid of `nx * ny` cells.
    pub fn extents(self, nx: usize, ny: usize) -> (usize, usize) {
        match self {
            Location::Cell => (nx, ny),
            Location::XFace => (nx + 1, ny),
            Location::YFace => (nx, ny + 1),
        }
    }
}

/// Boundary condition applied on one side of the domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bc {
    /// Prescribe the boundary value. Cell-centred fields place the wall on the
    /// boundary face, so the ghost cell is `2 * wall - interior`.
    Dirichlet(f64),
    /// Zero normal derivative: ghost values mirror the adjacent interior layer.
    Neumann,
    /// Wrap around to the opposite side of the domain.
    Periodic,
}

/// Boundary conditions for all four sides of the domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// Boundary at the low `x` end.
    pub left: Bc,
    /// Boundary at the high `x` end.
    pub right: Bc,
    /// Boundary at the low `y` end.
    pub bottom: Bc,
    /// Boundary at the high `y` end.
    pub top: Bc,
}

impl Bounds {
    /// Adiabatic/reflective walls on every side.
    pub fn neumann() -> Self {
        Self {
            left: Bc::Neumann,
            right: Bc::Neumann,
            bottom: Bc::Neumann,
            top: Bc::Neumann,
        }
    }

    /// A periodic domain in both directions.
    pub fn periodic() -> Self {
        Self {
            left: Bc::Periodic,
            right: Bc::Periodic,
            bottom: Bc::Periodic,
            top: Bc::Periodic,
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
        }
    }
}

impl Default for Bounds {
    fn default() -> Self {
        Self::neumann()
    }
}

/// Why a grid could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GridError {
    /// One of the axis counts was zero.
    Empty,
    /// The extent along an axis was not positive and finite.
    DegenerateAxis,
    /// A coordinate was not finite.
    NonFinite,
    /// A scalar field with ghost cells would exceed the addressable size.
    TooLarge,
}

impl fmt::Display for GridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GridError::TooLarge => write!(f, "grid is too large for a field with ghost cells"),
            GridError::Empty => write!(f, "a grid needs at least one cell per axis"),
            GridError::DegenerateAxis => write!(f, "grid extents must be positive and finite"),
            GridError::NonFinite => write!(f, "grid origin must be finite"),
        }
    }
}

impl std::error::Error for GridError {}

/// Check the largest scalar face field, including one extra normal sample
/// and a ghost layer at both ends of each axis, before any allocation.
pub(crate) fn validate_storage(shape: &[usize]) -> Result<(), GridError> {
    for normal in 0..shape.len() {
        let bytes = shape
            .iter()
            .enumerate()
            .try_fold(size_of::<f64>(), |bytes, (axis, &n)| {
                bytes.checked_mul(n.checked_add(2 + usize::from(axis == normal))?)
            });
        if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(GridError::TooLarge);
        }
    }
    Ok(())
}

/// A uniform rectangular grid of cells, centred on `(x0, y0)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid2D {
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
}

impl Grid2D {
    /// Builds a grid covering `[x0, x1] x [y0, y1]` with `nx * ny` cells.
    pub fn new(
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        nx: usize,
        ny: usize,
    ) -> Result<Self, GridError> {
        if nx == 0 || ny == 0 {
            return Err(GridError::Empty);
        }
        validate_storage(&[nx, ny])?;
        if !x0.is_finite() || !y0.is_finite() {
            return Err(GridError::NonFinite);
        }
        let dx = (x1 - x0) / nx as f64;
        let dy = (y1 - y0) / ny as f64;
        let volume = dx * dy;
        if dx <= 0.0 || dy <= 0.0 || !volume.is_finite() || volume <= 0.0 {
            return Err(GridError::DegenerateAxis);
        }
        Ok(Self {
            nx,
            ny,
            dx,
            dy,
            x0,
            y0,
        })
    }

    /// Keep the parent's exact spacing so adjacent bricks compute identical
    /// shared-face fluxes even when the origin is far from zero.
    pub(crate) fn padded_brick(&self, [x0, y0]: [f64; 2], side: usize) -> Result<Self, GridError> {
        validate_storage(&[side; 2])?;
        if !x0.is_finite() || !y0.is_finite() {
            return Err(GridError::NonFinite);
        }
        Ok(Self {
            nx: side,
            ny: side,
            x0,
            y0,
            ..*self
        })
    }

    /// Builds an `n * n` grid over `[0, extent]^2`.
    pub fn square(extent: f64, n: usize) -> Result<Self, GridError> {
        Self::new(0.0, 0.0, extent, extent, n, n)
    }

    /// Cells along `x`.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Cells along `y`.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Cell width along `x`.
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// Cell height along `y`.
    pub fn dy(&self) -> f64 {
        self.dy
    }

    /// Low corner of the domain.
    pub fn origin(&self) -> [f64; 2] {
        [self.x0, self.y0]
    }

    /// Total number of interior cells.
    pub fn cell_count(&self) -> usize {
        self.nx * self.ny
    }

    /// Cell volume for a unit-thick two-dimensional domain.
    pub fn volume(&self) -> f64 {
        self.dx * self.dy
    }

    /// Area of a face whose normal is `x` (spans `dy`, unit thickness).
    pub fn face_area_x(&self) -> f64 {
        self.dy
    }

    /// Area of a face whose normal is `y` (spans `dx`, unit thickness).
    pub fn face_area_y(&self) -> f64 {
        self.dx
    }

    /// Centre of interior cell `(i, j)`.
    pub fn cell_center(&self, i: usize, j: usize) -> [f64; 2] {
        [
            self.x0 + (i as f64 + 0.5) * self.dx,
            self.y0 + (j as f64 + 0.5) * self.dy,
        ]
    }

    /// Whether `(i, j)` addresses an interior cell.
    pub fn contains(&self, i: isize, j: isize) -> bool {
        i >= 0 && j >= 0 && (i as usize) < self.nx && (j as usize) < self.ny
    }

    /// Row-major flat index of interior cell `(i, j)`.
    pub fn flat_index(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    /// Iterates over interior cells in row-major order.
    pub fn iter_cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.ny).flat_map(move |j| (0..self.nx).map(move |i| (i, j)))
    }

    /// The four axis neighbours of a cell, in west, east, south, north order.
    ///
    /// Indices may fall in the ghost ring; the caller decides whether that is
    /// meaningful (for example, a solid boundary).
    pub fn neighbours(&self, i: isize, j: isize) -> [(isize, isize); 4] {
        [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
    }
}

/// A boolean mask over the interior cells of a grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    nx: usize,
    ny: usize,
    mask: Vec<bool>,
}

impl Region {
    /// An empty region matching `grid`.
    pub fn empty(grid: &Grid2D) -> Self {
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            mask: vec![false; grid.cell_count()],
        }
    }

    /// Every cell of `grid`.
    pub fn full(grid: &Grid2D) -> Self {
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            mask: vec![true; grid.cell_count()],
        }
    }

    /// A region selected by a predicate on cell centres.
    pub fn from_fn(grid: &Grid2D, mut include: impl FnMut(f64, f64) -> bool) -> Self {
        let mut mask = vec![false; grid.cell_count()];
        for (i, j) in grid.iter_cells() {
            let [x, y] = grid.cell_center(i, j);
            mask[grid.flat_index(i, j)] = include(x, y);
        }
        Self {
            nx: grid.nx(),
            ny: grid.ny(),
            mask,
        }
    }

    /// Cells whose centres lie inside a circle.
    pub fn disk(grid: &Grid2D, center: [f64; 2], radius: f64) -> Self {
        let r2 = radius * radius;
        Self::from_fn(grid, |x, y| {
            let dx = x - center[0];
            let dy = y - center[1];
            dx * dx + dy * dy <= r2
        })
    }

    /// Whether this region was built for `grid`.
    pub fn matches(&self, grid: &Grid2D) -> bool {
        self.nx == grid.nx() && self.ny == grid.ny()
    }

    /// Whether interior cell `(i, j)` is selected.
    pub fn contains(&self, i: usize, j: usize) -> bool {
        i < self.nx && j < self.ny && self.mask[j * self.nx + i]
    }

    /// Selects a single cell.
    pub fn insert(&mut self, i: usize, j: usize) {
        if i < self.nx && j < self.ny {
            self.mask[j * self.nx + i] = true;
        }
    }

    /// Clears a single cell.
    pub fn remove(&mut self, i: usize, j: usize) {
        if i < self.nx && j < self.ny {
            self.mask[j * self.nx + i] = false;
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

    /// Area of the region for a unit-thick domain.
    pub fn area(&self, grid: &Grid2D) -> f64 {
        self.count() as f64 * grid.volume()
    }

    /// Iterates over the selected cells.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let nx = self.nx;
        self.mask
            .iter()
            .enumerate()
            .filter(|(_, selected)| **selected)
            .map(move |(index, _)| (index % nx, index / nx))
    }

    /// The set of cells not selected.
    pub fn complement(&self) -> Self {
        Self {
            nx: self.nx,
            ny: self.ny,
            mask: self.mask.iter().map(|selected| !selected).collect(),
        }
    }

    /// Cells selected by either region. The two must share a grid shape.
    pub fn union(&self, other: &Region) -> Region {
        self.combine(other, |a, b| a || b)
    }

    /// Cells selected by both regions.
    pub fn intersection(&self, other: &Region) -> Region {
        self.combine(other, |a, b| a && b)
    }

    /// Cells of `self` that are not in `other`.
    pub fn difference(&self, other: &Region) -> Region {
        self.combine(other, |a, b| a && !b)
    }

    fn combine(&self, other: &Region, f: impl Fn(bool, bool) -> bool) -> Region {
        assert!(
            self.nx == other.nx && self.ny == other.ny,
            "regions belong to grids of different shapes"
        );
        Region {
            nx: self.nx,
            ny: self.ny,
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
    use super::{Grid2D, Region};

    #[test]
    fn grid_metrics_follow_uniform_spacing() {
        let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 20, 10).unwrap();
        assert_eq!(grid.nx(), 20);
        assert_eq!(grid.dx(), 0.1);
        assert_eq!(grid.dy(), 0.1);
        assert!((grid.volume() - 0.01).abs() < 1e-15);
        assert!((grid.face_area_x() - 0.1).abs() < 1e-15);
        assert!((grid.face_area_y() - 0.1).abs() < 1e-15);
        assert_eq!(grid.cell_center(0, 0), [0.05, 0.05]);
        assert_eq!(grid.cell_count(), 200);
    }

    #[test]
    fn grid_rejects_degenerate_input() {
        assert!(Grid2D::new(0.0, 0.0, 1.0, 1.0, 0, 4).is_err());
        assert!(Grid2D::new(0.0, 0.0, 0.0, 1.0, 4, 4).is_err());
        assert!(Grid2D::new(f64::NAN, 0.0, 1.0, 1.0, 4, 4).is_err());
    }

    #[test]
    fn neighbours_include_the_ghost_ring() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        assert_eq!(grid.neighbours(0, 0), [(-1, 0), (1, 0), (0, -1), (0, 1)]);
        assert_eq!(grid.neighbours(3, 3), [(2, 3), (4, 3), (3, 2), (3, 4)]);
    }

    #[test]
    fn region_algebra_uses_cell_centres() {
        let grid = Grid2D::square(2.0, 100).unwrap();
        let disk = Region::disk(&grid, [1.0, 1.0], 0.05);
        let fluid = disk.complement();
        assert_eq!(disk.count() + fluid.count(), grid.cell_count());
        assert!(disk.count() > 0);
        // The analytic area is pi r^2; a 2 cm cell approximates it within 60 %.
        assert!((disk.area(&grid) - std::f64::consts::PI * 0.05 * 0.05).abs() < 4e-3);
        assert!(disk.intersection(&fluid).is_empty());
        assert_eq!(disk.union(&fluid), Region::full(&grid));
        assert!(disk.difference(&Region::full(&grid)).is_empty());
    }
}
