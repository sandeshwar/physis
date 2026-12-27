//! A dense two-dimensional scalar state.
//!
//! [`Field`] is the state the surrogate moves: `nx * ny` cell values in
//! row-major order on the same cell-centred lattice as
//! [`physis_discir::Grid2D`]. It converts to and from the finite-volume
//! solver's [`physis_discir::Scalar2D`] so training data and benchmarks come
//! from the real solver, and it owns the reductions the audit needs (exact
//! total, largest magnitude, range).

use physis_discir::{Grid2D, Scalar2D};

/// A dense scalar field on an `nx * ny` cell-centred lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    nx: usize,
    ny: usize,
    values: Vec<f64>,
}

/// Why a field could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldError {
    /// An axis had zero cells.
    Empty,
    /// The value buffer did not hold `nx * ny` entries.
    LengthMismatch,
}

impl std::fmt::Display for FieldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldError::Empty => write!(f, "a field needs at least one cell per axis"),
            FieldError::LengthMismatch => write!(f, "value buffer length does not match the shape"),
        }
    }
}

impl std::error::Error for FieldError {}

impl Field {
    /// A zero field of the given shape.
    ///
    /// # Panics
    ///
    /// Panics for an empty axis or a field size that overflows usize.
    pub fn zeros(nx: usize, ny: usize) -> Self {
        assert!(nx > 0 && ny > 0, "a field needs at least one cell per axis");
        Self {
            nx,
            ny,
            values: vec![0.0; nx.checked_mul(ny).expect("field size overflows usize")],
        }
    }

    /// A field from a row-major value buffer.
    ///
    /// # Errors
    ///
    /// Returns [`FieldError`] when the shape is empty or the buffer length
    /// does not match.
    pub fn from_values(nx: usize, ny: usize, values: Vec<f64>) -> Result<Self, FieldError> {
        if nx == 0 || ny == 0 {
            return Err(FieldError::Empty);
        }
        if nx.checked_mul(ny) != Some(values.len()) {
            return Err(FieldError::LengthMismatch);
        }
        Ok(Self { nx, ny, values })
    }

    /// Copies a finite-volume scalar field off its ghost-ringed grid.
    pub fn from_scalar2d(field: &Scalar2D) -> Self {
        let grid = field.grid();
        let mut values = Vec::with_capacity(grid.cell_count());
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                values.push(field.value(i as isize, j as isize));
            }
        }
        Self::from_values(grid.nx(), grid.ny(), values)
            .expect("a solver field has a matching cell count")
    }

    /// Writes this field onto a finite-volume grid, leaving the ghost layer to
    /// the boundary conditions.
    pub fn to_scalar2d(&self, grid: &Grid2D) -> Scalar2D {
        assert_eq!(
            (self.nx, self.ny),
            (grid.nx(), grid.ny()),
            "field shape does not match the grid"
        );
        let mut out = Scalar2D::cell(grid.clone());
        for j in 0..self.ny {
            for i in 0..self.nx {
                out.set_value(i, j, self.values[i + j * self.nx]);
            }
        }
        out
    }

    /// Cells along `x`.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Cells along `y`.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the field has no cells (never: at least one per axis).
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The row-major values.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutable access to the row-major values.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Value of cell `(i, j)`.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i + j * self.nx]
    }

    /// Sets cell `(i, j)`.
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.values[i + j * self.nx] = value;
    }

    /// Whether every value is finite.
    pub fn is_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }

    /// Smallest interior value.
    pub fn min(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// Largest interior value.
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
            (self.nx, self.ny),
            (other.nx, other.ny),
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
    use super::Field;

    #[test]
    fn rejects_overflowing_buffer_dimensions() {
        assert_eq!(
            Field::from_values(usize::MAX, 2, vec![]),
            Err(crate::field::FieldError::LengthMismatch)
        );
    }

    #[test]
    fn round_trips_through_the_solver_grid() {
        let grid = physis_discir::Grid2D::square(1.0, 8).unwrap();
        let mut field = Field::zeros(8, 8);
        for j in 0..8 {
            for i in 0..8 {
                field.set(i, j, (i as f64) - 2.0 * (j as f64));
            }
        }
        let back = Field::from_scalar2d(&field.to_scalar2d(&grid));
        assert_eq!(field, back);
    }

    #[test]
    fn reductions_cover_the_interior() {
        let mut field = Field::zeros(4, 3);
        field.set(1, 2, 3.0);
        field.set(0, 0, -1.0);
        assert_eq!(field.min(), -1.0);
        assert_eq!(field.max(), 3.0);
        assert_eq!(field.range(), 4.0);
        assert_eq!(field.max_abs(), 3.0);
        assert!((field.mean() - 2.0 / 12.0).abs() < 1e-15);
    }
}
