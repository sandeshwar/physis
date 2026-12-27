//! A dense three-dimensional scalar state.
//!
//! [`Field3D`] is the 3D companion of [`crate::field::Field`]: `nx * ny * nz`
//! cell values in `i + nx * (j + ny * k)` order, the same ordering as
//! [`physis_discir::Grid3D::flat_index`]. It converts to and from the
//! finite-volume solver's [`physis_discir::Scalar3D`] so training data and
//! benchmarks come from the real solver, and it owns the reductions the
//! conservation audit needs.

use physis_discir::{Grid3D, Scalar3D};

use crate::field::FieldError;

/// A dense scalar field on an `nx * ny * nz` cell-centred lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Field3D {
    nx: usize,
    ny: usize,
    nz: usize,
    values: Vec<f64>,
}

impl Field3D {
    /// A zero field of the given shape.
    ///
    /// # Panics
    ///
    /// Panics when any axis is zero.
    pub fn zeros(nx: usize, ny: usize, nz: usize) -> Self {
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "a field needs at least one cell per axis"
        );
        Self {
            nx,
            ny,
            nz,
            values: vec![
                0.0;
                nx.checked_mul(ny)
                    .and_then(|n| n.checked_mul(nz))
                    .expect("field size overflows usize")
            ],
        }
    }

    /// A field from a flat value buffer in `i + nx * (j + ny * k)` order.
    ///
    /// # Errors
    ///
    /// Returns [`FieldError`] when an axis is empty or the buffer length does
    /// not match the shape.
    pub fn from_values(
        nx: usize,
        ny: usize,
        nz: usize,
        values: Vec<f64>,
    ) -> Result<Self, FieldError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FieldError::Empty);
        }
        if nx.checked_mul(ny).and_then(|n| n.checked_mul(nz)) != Some(values.len()) {
            return Err(FieldError::LengthMismatch);
        }
        Ok(Self { nx, ny, nz, values })
    }

    /// Copies a finite-volume scalar field off its ghost-ringed grid.
    pub fn from_scalar3d(field: &Scalar3D) -> Self {
        let grid = field.grid();
        let mut values = Vec::with_capacity(grid.cell_count());
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    values.push(field.value(i as isize, j as isize, k as isize));
                }
            }
        }
        Self::from_values(grid.nx(), grid.ny(), grid.nz(), values)
            .expect("a solver field has a matching cell count")
    }

    /// Writes this field onto a finite-volume grid, leaving the ghost layer to
    /// the boundary conditions.
    pub fn to_scalar3d(&self, grid: &Grid3D) -> Scalar3D {
        assert_eq!(
            (self.nx, self.ny, self.nz),
            (grid.nx(), grid.ny(), grid.nz()),
            "field shape does not match the grid"
        );
        let mut out = Scalar3D::cell(grid.clone());
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    out.set_value(i, j, k, self.values[self.index(i, j, k)]);
                }
            }
        }
        out
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + self.ny * k)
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

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the field has no cells (never: at least one per axis).
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The flat values in `i + nx * (j + ny * k)` order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutable access to the flat values.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Value of cell `(i, j, k)`.
    pub fn get(&self, i: usize, j: usize, k: usize) -> f64 {
        self.values[self.index(i, j, k)]
    }

    /// Sets cell `(i, j, k)`.
    pub fn set(&mut self, i: usize, j: usize, k: usize, value: f64) {
        let slot = self.index(i, j, k);
        self.values[slot] = value;
    }

    /// Whether every value is finite.
    pub fn is_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }

    /// Smallest value.
    pub fn min(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Largest value.
    pub fn max(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Spread `max - min`.
    pub fn range(&self) -> f64 {
        self.max() - self.min()
    }

    /// Largest absolute value.
    pub fn max_abs(&self) -> f64 {
        self.values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// Arithmetic mean of the cell values.
    pub fn mean(&self) -> f64 {
        let total: f64 = self.values.iter().sum();
        total / self.values.len() as f64
    }

    /// Euclidean norm of the values.
    pub fn l2(&self) -> f64 {
        self.values.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// Adds the same constant to every cell.
    pub fn shift(&mut self, offset: f64) {
        for value in &mut self.values {
            *value += offset;
        }
    }

    /// Euclidean distance to another field of the same shape.
    pub fn distance(&self, other: &Self) -> f64 {
        assert_eq!(
            (self.nx, self.ny, self.nz),
            (other.nx, other.ny, other.nz),
            "fields have different shapes"
        );
        self.values
            .iter()
            .zip(&other.values)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }

    /// Relative L2 error against a reference field, `|self - reference| / |reference|`.
    pub fn relative_error(&self, reference: &Self) -> f64 {
        let denominator = reference.l2();
        if denominator == 0.0 {
            return self.distance(reference);
        }
        self.distance(reference) / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::Field3D;

    #[test]
    fn rejects_overflowing_buffer_dimensions() {
        assert_eq!(
            Field3D::from_values(2, usize::MAX, 2, vec![]),
            Err(crate::field::FieldError::LengthMismatch)
        );
    }

    #[test]
    fn round_trips_through_the_solver_grid() {
        let grid = physis_discir::Grid3D::cube(1.0, 4).unwrap();
        let mut field = Field3D::zeros(4, 4, 4);
        for k in 0..4 {
            for j in 0..4 {
                for i in 0..4 {
                    field.set(i, j, k, i as f64 - 2.0 * j as f64 + 0.5 * k as f64);
                }
            }
        }
        let back = Field3D::from_scalar3d(&field.to_scalar3d(&grid));
        assert_eq!(field, back);
    }

    #[test]
    fn reductions_cover_the_interior() {
        let mut field = Field3D::zeros(3, 3, 3);
        field.set(1, 1, 1, 3.0);
        field.set(0, 0, 0, -1.0);
        assert_eq!(field.min(), -1.0);
        assert_eq!(field.max(), 3.0);
        assert_eq!(field.range(), 4.0);
        assert_eq!(field.max_abs(), 3.0);
        assert!((field.mean() - 2.0 / 27.0).abs() < 1e-15);
    }
}
