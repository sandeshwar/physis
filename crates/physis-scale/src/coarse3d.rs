//! Coarse 3D model built from periodic effective tensors.
//!
//! The 3D analogue of the coarse half of [`crate::zoom::Model`]: a fine cubic
//! field is partitioned into `ratio x ratio x ratio` blocks, each block is
//! upscaled by [`crate::cell3d::upscale3d`], and steady diffusion is solved on
//! the coarse grid. It is the baseline the full 3D zoom (still deferred) would
//! refine locally.

use physis_space::SpaceError3;

use crate::cell3d::upscale3d;
use crate::field3d::FineField3D;
use crate::grid::Edge;
use crate::grid3d::{Sides3, Solution3, SolveError3, Steady3};
use crate::tensor3d::{Bounds3, Tensor3};

/// Why a 3D coarse model could not be built, solved or zoomed.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError3 {
    /// The fine field does not factor into `ratio^3` blocks.
    Shape {
        fine: (usize, usize, usize),
        ratio: usize,
    },
    /// The ratio does not correspond to a single `physis_space` 3D tile.
    UnsupportedRatio(usize),
    /// A cell index is outside the coarse grid.
    CellOutOfRange {
        cell: (usize, usize, usize),
        coarse: (usize, usize, usize),
    },
    /// Periodicity in `relaxation` or `ratio`.
    BadConfig,
    /// A block upscaling step failed.
    Upscale(crate::cell::UpscaleError),
    /// A coarse solve failed.
    Solve(SolveError3),
    /// A patch tile allocation failed.
    Space(SpaceError3),
}

impl std::fmt::Display for ModelError3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape { fine, ratio } => write!(
                f,
                "fine field {fine:?} does not split into {ratio} x {ratio} x {ratio} blocks"
            ),
            Self::UnsupportedRatio(ratio) => write!(
                f,
                "ratio {ratio} is not one physis-space 3D tile (8, 16, 32 or 64)"
            ),
            Self::CellOutOfRange { cell, coarse } => {
                write!(f, "coarse cell {cell:?} is outside the {coarse:?} grid")
            }
            Self::BadConfig => write!(f, "zoom relaxation must lie in (0, 1]"),
            Self::Upscale(err) => write!(f, "upscaling failed: {err}"),
            Self::Solve(err) => write!(f, "coarse solve failed: {err}"),
            Self::Space(err) => write!(f, "patch tile allocation failed: {err}"),
        }
    }
}

impl std::error::Error for ModelError3 {}

/// A fine field, its cubic coarse partition and the periodic effective tensors.
#[derive(Debug, Clone)]
pub struct Model3 {
    pub(crate) fine: FineField3D,
    pub(crate) ratio: usize,
    pub(crate) coarse: (usize, usize, usize),
    pub(crate) base: Vec<Tensor3>,
    pub(crate) bounds: Vec<Bounds3>,
}

impl Model3 {
    /// Upscales every `ratio^3` block of `fine`.
    pub fn new(fine: FineField3D, ratio: usize) -> Result<Self, ModelError3> {
        let shape = (fine.nx(), fine.ny(), fine.nz());
        if ratio == 0
            || !shape.0.is_multiple_of(ratio)
            || !shape.1.is_multiple_of(ratio)
            || !shape.2.is_multiple_of(ratio)
        {
            return Err(ModelError3::Shape { fine: shape, ratio });
        }
        let coarse = (shape.0 / ratio, shape.1 / ratio, shape.2 / ratio);
        let mut base = Vec::with_capacity(coarse.0 * coarse.1 * coarse.2);
        let mut bounds = Vec::with_capacity(coarse.0 * coarse.1 * coarse.2);
        for ck in 0..coarse.2 {
            for cj in 0..coarse.1 {
                for ci in 0..coarse.0 {
                    let block = fine
                        .block(ci * ratio, cj * ratio, ck * ratio, ratio, ratio, ratio)
                        .ok_or(ModelError3::Shape { fine: shape, ratio })?;
                    let up = upscale3d(&block).map_err(ModelError3::Upscale)?;
                    bounds.push(Bounds3::of(&block));
                    base.push(up.tensor);
                }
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

    pub fn fine(&self) -> &FineField3D {
        &self.fine
    }

    pub fn coarse_shape(&self) -> (usize, usize, usize) {
        self.coarse
    }

    pub fn ratio(&self) -> usize {
        self.ratio
    }

    /// Periodic effective tensors, the coarse-only model.
    pub fn effective_tensors(&self) -> &[Tensor3] {
        &self.base
    }

    /// Honest bounds of every coarse cell's block.
    pub fn bounds(&self) -> &[Bounds3] {
        &self.bounds
    }

    pub(crate) fn index(&self, cell: (usize, usize, usize)) -> usize {
        (cell.2 * self.coarse.1 + cell.1) * self.coarse.0 + cell.0
    }

    /// Solves the coarse model with explicit west and east sides.
    pub fn solve_with(
        &self,
        tensors: &[Tensor3],
        west: Edge,
        east: Edge,
    ) -> Result<Solution3, ModelError3> {
        let h = 1.0 / self.coarse.0 as f64;
        Steady3::new(
            self.coarse.0,
            self.coarse.1,
            self.coarse.2,
            h,
            tensors,
            Sides3 {
                west,
                east,
                ..Sides3::default()
            },
        )
        .solve()
        .map_err(ModelError3::Solve)
    }

    /// Solves the coarse model: `u = 0` on the west wall, `u = 1` on the east
    /// wall, insulated on the other four sides.
    pub fn solve(&self, tensors: &[Tensor3]) -> Result<Solution3, ModelError3> {
        self.solve_with(tensors, Edge::Dirichlet(0.0), Edge::Dirichlet(1.0))
    }

    /// The coarse-only solution with the periodic effective tensors.
    pub fn coarse_only(&self) -> Result<Solution3, ModelError3> {
        self.solve(&self.base)
    }

    /// Index of a coarse cell in the flat tensor buffers.
    pub fn flat_index(&self, cell: (usize, usize, usize)) -> usize {
        self.index(cell)
    }
}
