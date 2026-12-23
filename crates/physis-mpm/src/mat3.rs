//! A dense 3×3 matrix for deformation gradients and velocity gradients.
//!
//! Row-major, plain `f64`, no linear-algebra dependency. Only the operations
//! MPM needs are here: products, transpose, determinant, inverse, the
//! Frobenius norm and the outer product of two vectors.

use std::ops::{Add, Mul, Neg, Sub};

/// A row-major 3×3 matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    /// Rows of the matrix.
    pub rows: [[f64; 3]; 3],
}

impl Mat3 {
    /// The identity.
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// The zero matrix.
    pub const ZERO: Self = Self {
        rows: [[0.0; 3]; 3],
    };

    /// Builds a matrix from its rows.
    pub fn from_rows(rows: [[f64; 3]; 3]) -> Self {
        Self { rows }
    }

    /// A diagonal matrix.
    pub fn diag(values: [f64; 3]) -> Self {
        Self {
            rows: [
                [values[0], 0.0, 0.0],
                [0.0, values[1], 0.0],
                [0.0, 0.0, values[2]],
            ],
        }
    }

    /// `I + scale * other`.
    pub fn identity_plus(scale: f64, other: &Self) -> Self {
        Self::IDENTITY + other.scale(scale)
    }

    /// Component-wise scale.
    pub fn scale(&self, factor: f64) -> Self {
        let mut out = *self;
        for row in &mut out.rows {
            for value in row {
                *value *= factor;
            }
        }
        out
    }

    /// Transpose.
    pub fn transpose(&self) -> Self {
        let r = self.rows;
        Self::from_rows([
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ])
    }

    /// Determinant.
    pub fn determinant(&self) -> f64 {
        let r = self.rows;
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    /// Inverse, if the matrix is invertible.
    pub fn inverse(&self) -> Option<Self> {
        let det = self.determinant();
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let r = self.rows;
        let inv_det = 1.0 / det;
        Some(Self::from_rows([
            [
                (r[1][1] * r[2][2] - r[1][2] * r[2][1]) * inv_det,
                (r[0][2] * r[2][1] - r[0][1] * r[2][2]) * inv_det,
                (r[0][1] * r[1][2] - r[0][2] * r[1][1]) * inv_det,
            ],
            [
                (r[1][2] * r[2][0] - r[1][0] * r[2][2]) * inv_det,
                (r[0][0] * r[2][2] - r[0][2] * r[2][0]) * inv_det,
                (r[0][2] * r[1][0] - r[0][0] * r[1][2]) * inv_det,
            ],
            [
                (r[1][0] * r[2][1] - r[1][1] * r[2][0]) * inv_det,
                (r[0][1] * r[2][0] - r[0][0] * r[2][1]) * inv_det,
                (r[0][0] * r[1][1] - r[0][1] * r[1][0]) * inv_det,
            ],
        ]))
    }

    /// Matrix–vector product.
    pub fn mul_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rows;
        [
            r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
        ]
    }

    /// Squared Frobenius norm, `tr(AᵀA)`.
    pub fn frobenius_squared(&self) -> f64 {
        self.rows
            .iter()
            .map(|row| row.iter().map(|value| value * value).sum::<f64>())
            .sum()
    }

    /// Trace.
    pub fn trace(&self) -> f64 {
        self.rows[0][0] + self.rows[1][1] + self.rows[2][2]
    }

    /// Outer product `a bᵀ`.
    pub fn outer(a: [f64; 3], b: [f64; 3]) -> Self {
        Self::from_rows([
            [a[0] * b[0], a[0] * b[1], a[0] * b[2]],
            [a[1] * b[0], a[1] * b[1], a[1] * b[2]],
            [a[2] * b[0], a[2] * b[1], a[2] * b[2]],
        ])
    }
}

impl Add for Mat3 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let mut out = self;
        for (row, other_row) in out.rows.iter_mut().zip(other.rows) {
            for (value, other_value) in row.iter_mut().zip(other_row) {
                *value += other_value;
            }
        }
        out
    }
}

impl Sub for Mat3 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + (-other)
    }
}

impl Neg for Mat3 {
    type Output = Self;

    fn neg(self) -> Self {
        self.scale(-1.0)
    }
}

impl Mul for Mat3 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let a = self.rows;
        let b = other.rows;
        let mut out = [[0.0; 3]; 3];
        for (row_out, row_a) in out.iter_mut().zip(a) {
            for (column, value) in row_out.iter_mut().enumerate() {
                *value =
                    row_a[0] * b[0][column] + row_a[1] * b[1][column] + row_a[2] * b[2][column];
            }
        }
        Self::from_rows(out)
    }
}

/// Dot product of two 3-vectors.
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Euclidean norm of a 3-vector.
pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::Mat3;

    #[test]
    fn inverse_times_matrix_is_identity() {
        let m = Mat3::from_rows([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]]);
        let product = m * m.inverse().unwrap();
        for (row, identity_row) in product.rows.iter().zip(Mat3::IDENTITY.rows) {
            for (value, identity) in row.iter().zip(identity_row) {
                assert!((value - identity).abs() < 1e-14, "{value} vs {identity}");
            }
        }
    }

    #[test]
    fn outer_product_times_vector() {
        let a = [1.0, 2.0, -1.0];
        let b = [0.5, -3.0, 2.0];
        let projected = Mat3::outer(a, b).mul_vec(b);
        let expected = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        for (value, component) in projected.iter().zip(a) {
            assert_eq!(*value, component * expected);
        }
    }
}
