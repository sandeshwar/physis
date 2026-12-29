//! Steady diffusion on a uniform cell-centred grid with per-cell tensors.
//!
//! The discrete problem is the two-point flux finite-volume (TPFA) form of
//!
//! ```text
//! -div( K grad u ) = 0
//! ```
//!
//! with transmissibility `T = harmonic(K_1, K_2)` on every interior face and
//! a half-cell tie `2 K` on every Dirichlet face. That choice is the one the
//! cell problems use, so the fine reference, the coarse model and the zoom
//! patches share a single discretisation and the errors that get reported are
//! errors of the *coefficient model*, not of the scheme.
//!
//! The functional is the flux energy `1/2 sum_faces T (u_R - u_L)^2`, which is
//! coercive once one side is tied down; a cell-centred diamond gradient would
//! not be, because a reflected ghost makes the gradient at a boundary cell
//! blind to odd modes. The price is that only the normal components of each
//! tensor enter the flux; the off-diagonals are measured and reported by
//! [`crate::cell::EffectiveMedium`], and a full-tensor (MPFA) scheme is
//! deferred (see ADR 0010).
//!
//! Dirichlet values enter through [`Edge::Dirichlet`] or, per cell,
//! [`Edge::Wall`], which is what a zoom patch uses for its macro boundary.
//! Neumann sides mirror the edge value, i.e. carry no tie.

use crate::field::FineField;
use crate::linalg::{CgReport, cg};
use crate::tensor::{Tensor, isotropic, mul_vec};

/// Boundary condition on one side of the domain.
#[derive(Debug, Clone, PartialEq)]
pub enum Edge {
    /// Constant wall value.
    Dirichlet(f64),
    /// Zero normal gradient.
    Neumann,
    /// One wall value per cell along the side.
    Wall(Vec<f64>),
}

/// Why a steady solve failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SolveError {
    /// A `Wall` edge has the wrong number of values.
    EdgeLength {
        /// Number of values supplied.
        supplied: usize,
        /// Number required.
        required: usize,
    },
    /// The grid has a degenerate axis.
    Degenerate,
    /// Conjugate gradients did not reach the tolerance.
    NotConverged(CgReport),
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdgeLength { supplied, required } => write!(
                f,
                "wall edge has {supplied} values, the side has {required} cells"
            ),
            Self::Degenerate => write!(f, "a steady solve needs a non-empty grid"),
            Self::NotConverged(report) => write!(
                f,
                "steady solve stagnated after {} iterations at residual {:.3e}",
                report.iterations, report.residual
            ),
        }
    }
}

impl std::error::Error for SolveError {}

/// Boundary sides, in fixed order. The default is insulated everywhere.
#[derive(Debug, Clone, PartialEq)]
pub struct Sides {
    pub west: Edge,
    pub east: Edge,
    pub south: Edge,
    pub north: Edge,
}

impl Default for Sides {
    fn default() -> Self {
        Self {
            west: Edge::Neumann,
            east: Edge::Neumann,
            south: Edge::Neumann,
            north: Edge::Neumann,
        }
    }
}

/// A steady problem: one tensor per cell plus four boundary sides.
#[derive(Debug, Clone)]
pub struct Steady<'a> {
    nx: usize,
    ny: usize,
    h: f64,
    tensors: &'a [Tensor],
    sides: Sides,
}

/// A converged steady field.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    nx: usize,
    ny: usize,
    h: f64,
    values: Vec<f64>,
}

impl Solution {
    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn h(&self) -> f64 {
        self.h
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Value at cell `(i, j)`.
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.values[j * self.nx + i]
    }

    /// Mean over an inclusive rectangular block of cells.
    pub fn mean_block(&self, i0: usize, j0: usize, w: usize, h: usize) -> f64 {
        let mut sum = 0.0;
        let mut count = 0;
        for j in j0..j0 + h {
            for i in i0..i0 + w {
                sum += self.values[j * self.nx + i];
                count += 1;
            }
        }
        sum / count as f64
    }

    /// Gradient at cell `(i, j)`: centred inside the domain and one-sided at
    /// the edges. Both are exact for a linear field, which is what the zoom's
    /// flux fit needs; the clamped alternative halves the boundary gradient.
    ///
    /// This is a diagnostic: the solver itself is flux based.
    /// A singleton axis has no resolved variation and contributes zero.
    pub fn gradient(&self, i: usize, j: usize) -> [f64; 2] {
        let value = |ii: usize, jj: usize| self.values[jj * self.nx + ii];
        let axis = |i: usize, j: usize, along_x: bool| {
            let (last, step) = if along_x {
                (self.nx - 1, 1usize)
            } else {
                (self.ny - 1, self.nx)
            };
            let flat = j * self.nx + i;
            if last == 0 {
                return 0.0;
            }
            if i == 0 && along_x || j == 0 && !along_x {
                (self.values[flat + step] - self.values[flat]) / self.h
            } else if i == last && along_x || j == last && !along_x {
                (self.values[flat] - self.values[flat - step]) / self.h
            } else if along_x {
                (value(i + 1, j) - value(i - 1, j)) / (2.0 * self.h)
            } else {
                (value(i, j + 1) - value(i, j - 1)) / (2.0 * self.h)
            }
        };
        [axis(i, j, true), axis(i, j, false)]
    }
}

/// One interior face: the two cells it joins and its transmissibility.
struct Face {
    a: usize,
    b: usize,
    t: f64,
}

impl<'a> Steady<'a> {
    /// Builds a problem with the given per-cell tensors and sides.
    pub fn new(nx: usize, ny: usize, h: f64, tensors: &'a [Tensor], sides: Sides) -> Self {
        Self {
            nx,
            ny,
            h,
            tensors,
            sides,
        }
    }

    /// Solves the problem with a tight tolerance.
    pub fn solve(&self) -> Result<Solution, SolveError> {
        self.solve_with_tolerance(1e-12, 40 * self.nx * self.ny + 200)
    }

    /// Solves the problem, returning a non-converged error rather than a
    /// silently wrong field.
    pub fn solve_with_tolerance(
        &self,
        tolerance: f64,
        max_iter: usize,
    ) -> Result<Solution, SolveError> {
        if self.nx == 0 || self.ny == 0 || !self.h.is_finite() || self.h <= 0.0 {
            return Err(SolveError::Degenerate);
        }
        assert_eq!(self.tensors.len(), self.nx * self.ny, "one tensor per cell");
        self.check_edge(&self.sides.west, self.ny)?;
        self.check_edge(&self.sides.east, self.ny)?;
        self.check_edge(&self.sides.south, self.nx)?;
        self.check_edge(&self.sides.north, self.nx)?;
        let Sides {
            west,
            east,
            south,
            north,
        } = &self.sides;

        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let normal_x = |p: usize| self.tensors[p][0][0];
        let normal_y = |p: usize| self.tensors[p][1][1];

        let mut faces = Vec::with_capacity(2 * n);
        for j in 0..ny {
            for i in 0..nx - 1 {
                let p = j * nx + i;
                faces.push(Face {
                    a: p,
                    b: p + 1,
                    t: harmonic(normal_x(p), normal_x(p + 1)),
                });
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx {
                let p = j * nx + i;
                faces.push(Face {
                    a: p,
                    b: p + nx,
                    t: harmonic(normal_y(p), normal_y(p + nx)),
                });
            }
        }

        let mut diag = vec![0.0; n];
        let mut b = vec![0.0; n];
        for face in &faces {
            diag[face.a] += face.t;
            diag[face.b] += face.t;
        }
        // Dirichlet ties. A half cell of resistance doubles the conductance.
        let tie = |diag: &mut [f64], b: &mut [f64], p: usize, t: f64, wall: f64| {
            diag[p] += t;
            b[p] += t * wall;
        };
        for j in 0..ny {
            let p = j * nx;
            if let Some(wall) = wall_value(west, j) {
                tie(&mut diag, &mut b, p, 2.0 * normal_x(p), wall);
            }
            let p = j * nx + nx - 1;
            if let Some(wall) = wall_value(east, j) {
                tie(&mut diag, &mut b, p, 2.0 * normal_x(p), wall);
            }
        }
        for i in 0..nx {
            let p = i;
            if let Some(wall) = wall_value(south, i) {
                tie(&mut diag, &mut b, p, 2.0 * normal_y(p), wall);
            }
            let p = (ny - 1) * nx + i;
            if let Some(wall) = wall_value(north, i) {
                tie(&mut diag, &mut b, p, 2.0 * normal_y(p), wall);
            }
        }

        let (x, report) = cg(
            n,
            |u: &[f64], out: &mut [f64]| {
                for (slot, d) in out.iter_mut().zip(&diag) {
                    *slot = 0.0;
                    let _ = d;
                }
                for p in 0..n {
                    out[p] = diag[p] * u[p];
                }
                for face in &faces {
                    out[face.a] -= face.t * u[face.b];
                    out[face.b] -= face.t * u[face.a];
                }
            },
            &diag,
            &b,
            tolerance,
            max_iter,
        );
        if !report.converged {
            return Err(SolveError::NotConverged(report));
        }
        Ok(Solution {
            nx,
            ny,
            h: self.h,
            values: x,
        })
    }

    fn check_edge(&self, edge: &Edge, expected: usize) -> Result<(), SolveError> {
        if let Edge::Wall(values) = edge
            && values.len() != expected
        {
            return Err(SolveError::EdgeLength {
                supplied: values.len(),
                required: expected,
            });
        }
        Ok(())
    }
}

/// Wall value at one position along a side, or `None` for a free side.
fn wall_value(edge: &Edge, index: usize) -> Option<f64> {
    match edge {
        Edge::Neumann => None,
        Edge::Dirichlet(v) => Some(*v),
        Edge::Wall(values) => Some(values[index]),
    }
}

/// Harmonic mean of two positive conductivities, the face rule everywhere in
/// this crate (it is what makes laminates exact).
pub fn harmonic(a: f64, b: f64) -> f64 {
    2.0 * a * b / (a + b)
}

/// Convenience: an isotropic steady problem over the unit square from a fine
/// field, owning the tensor buffer it needs.
pub struct IsotropicProblem {
    tensors: Vec<Tensor>,
    nx: usize,
    ny: usize,
}

impl IsotropicProblem {
    /// Builds `K = k I` per cell for a fine field.
    pub fn new(k: &FineField) -> Self {
        Self {
            tensors: k.values().iter().map(|&v| isotropic(v)).collect(),
            nx: k.nx(),
            ny: k.ny(),
        }
    }

    /// Solves with the provided sides over the unit square.
    pub fn solve(&self, sides: Sides) -> Result<Solution, SolveError> {
        let h = 1.0 / self.nx as f64;
        Steady::new(self.nx, self.ny, h, &self.tensors, sides).solve()
    }
}

/// Flux density through the east face predicted by a tensor `k` and a
/// gradient `g`, positive to the right. Used by the zoom's boundary check.
pub fn east_flux(k: &Tensor, g: [f64; 2]) -> f64 {
    mul_vec(k, g)[0]
}

/// Flux density through the north face, positive upwards.
pub fn north_flux(k: &Tensor, g: [f64; 2]) -> f64 {
    mul_vec(k, g)[1]
}

#[test]
fn gradient_is_zero_only_along_singleton_axes() {
    let field = Solution {
        nx: 1,
        ny: 2,
        h: 0.5,
        values: vec![1., 2.],
    };
    assert_eq!(field.gradient(0, 1), [0., 2.]);
    let field = Solution {
        nx: 1,
        ny: 1,
        h: 0.5,
        values: vec![1.],
    };
    assert_eq!(field.gradient(0, 0), [0., 0.]);
}
