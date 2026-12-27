//! A cell-centred 3D grid with a one-cell halo on every side.
//!
//! This is the three-dimensional twin of [`crate::Grid`]: `nx * ny * nz`
//! interior cells, padded by one ghost layer per axis, indexed
//! `(x + 1) + (y + 1) * stride_x + (z + 1) * stride_x * stride_y`. The transport
//! kernels resolve boundary conditions from the halo contract instead of
//! reading the uploaded ghost layer: Neumann mirrors the interior, Dirichlet
//! uses `2w - interior`, and periodic wraps.

use crate::device::GpuError;

/// Compute workgroup extents of the 3D transport stage kernel.
pub(crate) const WORKGROUP_X: u32 = 8;
pub(crate) const WORKGROUP_Y: u32 = 8;
pub(crate) const WORKGROUP_Z: u32 = 4;

/// A cell-centred 3D grid with a one-cell halo on every side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid3D {
    nx: u32,
    ny: u32,
    nz: u32,
}

impl Grid3D {
    /// Creates a grid with the given number of interior cells per axis.
    pub fn new(nx: u32, ny: u32, nz: u32) -> Result<Self, GpuError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(GpuError::InvalidConfig(
                "grid extents must be positive".to_owned(),
            ));
        }
        crate::support::check_grid_shape(&[nx, ny, nz])?;
        Ok(Self { nx, ny, nz })
    }

    /// Creates an `n * n * n` grid.
    pub fn cube(n: u32) -> Result<Self, GpuError> {
        Self::new(n, n, n)
    }

    /// Interior cells along `x`.
    #[must_use]
    pub fn nx(&self) -> u32 {
        self.nx
    }

    /// Interior cells along `y`.
    #[must_use]
    pub fn ny(&self) -> u32 {
        self.ny
    }

    /// Interior cells along `z`.
    #[must_use]
    pub fn nz(&self) -> u32 {
        self.nz
    }

    /// Number of samples per row including both halo cells.
    #[must_use]
    pub fn stride_x(&self) -> u32 {
        self.nx + 2
    }

    /// Number of samples per `x`-`y` plane including its halo rows.
    #[must_use]
    pub fn stride_y(&self) -> u32 {
        self.ny + 2
    }

    /// Total number of `f32` elements in a haloed field.
    #[must_use]
    pub fn len(&self) -> usize {
        let width = u64::from(self.stride_x());
        let height = u64::from(self.stride_y());
        let depth = u64::from(self.nz) + 2;
        (width * height * depth) as usize
    }

    /// True when the grid has no interior cells, which cannot happen.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Number of interior cells.
    #[must_use]
    pub fn cells(&self) -> u64 {
        u64::from(self.nx) * u64::from(self.ny) * u64::from(self.nz)
    }

    /// Buffer offset of interior cell `(x, y, z)`.
    #[must_use]
    pub fn index(&self, x: u32, y: u32, z: u32) -> usize {
        let stride_x = self.stride_x() as usize;
        let stride_y = self.stride_y() as usize;
        (z as usize + 1) * stride_y * stride_x + (y as usize + 1) * stride_x + (x as usize + 1)
    }

    pub(crate) fn dispatch_groups(&self) -> (u32, u32, u32) {
        (
            self.nx.div_ceil(WORKGROUP_X),
            self.ny.div_ceil(WORKGROUP_Y),
            self.nz.div_ceil(WORKGROUP_Z),
        )
    }
}
