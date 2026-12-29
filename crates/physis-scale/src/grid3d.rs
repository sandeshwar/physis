//! Steady diffusion in three dimensions on a uniform cell-centred grid.
//!
//! The 3D analogue of [`crate::grid`]: a seven-point two-point flux
//! finite-volume discretisation of `-div(K grad u) = 0` with harmonic face
//! transmissibilities and half-cell Dirichlet ties. Only the normal components
//! of each per-cell tensor enter the flux, exactly as in 2D, so the fine
//! reference, the coarse model and any zoom patch share one discretisation.

use crate::field3d::FineField3D;
use crate::grid::Edge;
use crate::linalg::{CgReport, cg};
use crate::tensor3d::{Tensor3, isotropic3, mul_vec3};

/// Why a 3D steady solve failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SolveError3 {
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

impl std::fmt::Display for SolveError3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdgeLength { supplied, required } => write!(
                f,
                "wall edge has {supplied} values, the side has {required} cells"
            ),
            Self::Degenerate => write!(f, "a 3D steady solve needs a non-empty grid"),
            Self::NotConverged(report) => write!(
                f,
                "3D steady solve stagnated after {} iterations at residual {:.3e}",
                report.iterations, report.residual
            ),
        }
    }
}

impl std::error::Error for SolveError3 {}

/// The six boundary sides. The default is insulated everywhere.
#[derive(Debug, Clone, PartialEq)]
pub struct Sides3 {
    pub west: Edge,
    pub east: Edge,
    pub south: Edge,
    pub north: Edge,
    pub bottom: Edge,
    pub top: Edge,
}

impl Default for Sides3 {
    fn default() -> Self {
        Self {
            west: Edge::Neumann,
            east: Edge::Neumann,
            south: Edge::Neumann,
            north: Edge::Neumann,
            bottom: Edge::Neumann,
            top: Edge::Neumann,
        }
    }
}

/// A 3D steady problem: one tensor per cell plus six boundary sides.
#[derive(Debug, Clone)]
pub struct Steady3<'a> {
    nx: usize,
    ny: usize,
    nz: usize,
    h: f64,
    tensors: &'a [Tensor3],
    sides: Sides3,
}

/// A converged 3D steady field.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution3 {
    nx: usize,
    ny: usize,
    nz: usize,
    h: f64,
    values: Vec<f64>,
}

impl Solution3 {
    pub fn nx(&self) -> usize {
        self.nx
    }

    pub fn ny(&self) -> usize {
        self.ny
    }

    pub fn nz(&self) -> usize {
        self.nz
    }

    pub fn h(&self) -> f64 {
        self.h
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Value at cell `(i, j, k)`.
    pub fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.values[(k * self.ny + j) * self.nx + i]
    }

    /// Mean over an inclusive `w x h x d` block of cells.
    pub fn mean_block(&self, i0: usize, j0: usize, k0: usize, w: usize, h: usize, d: usize) -> f64 {
        let mut sum = 0.0;
        let mut count = 0;
        for k in k0..k0 + d {
            for j in j0..j0 + h {
                for i in i0..i0 + w {
                    sum += self.values[(k * self.ny + j) * self.nx + i];
                    count += 1;
                }
            }
        }
        sum / count as f64
    }

    /// Gradient at cell `(i, j, k)`: centred inside the domain and one-sided
    /// at the edges. Exact for a linear field.
    /// A singleton axis has no resolved variation and contributes zero.
    pub fn gradient(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let at = |ii: usize, jj: usize, kk: usize| self.values[(kk * self.ny + jj) * self.nx + ii];
        let axis = |along: usize| {
            let (coord, last) = match along {
                0 => (i, self.nx - 1),
                1 => (j, self.ny - 1),
                _ => (k, self.nz - 1),
            };
            if last == 0 {
                return 0.0;
            }
            if coord == 0 {
                let next = match along {
                    0 => at(i + 1, j, k),
                    1 => at(i, j + 1, k),
                    _ => at(i, j, k + 1),
                };
                (next - at(i, j, k)) / self.h
            } else if coord == last {
                let prev = match along {
                    0 => at(i - 1, j, k),
                    1 => at(i, j - 1, k),
                    _ => at(i, j, k - 1),
                };
                (at(i, j, k) - prev) / self.h
            } else {
                let (next, prev) = match along {
                    0 => (at(i + 1, j, k), at(i - 1, j, k)),
                    1 => (at(i, j + 1, k), at(i, j - 1, k)),
                    _ => (at(i, j, k + 1), at(i, j, k - 1)),
                };
                (next - prev) / (2.0 * self.h)
            }
        };
        [axis(0), axis(1), axis(2)]
    }
}

/// One interior face: the two cells it joins and its transmissibility.
struct Face {
    a: usize,
    b: usize,
    t: f64,
}

impl<'a> Steady3<'a> {
    /// Builds a problem with the given per-cell tensors and sides.
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        h: f64,
        tensors: &'a [Tensor3],
        sides: Sides3,
    ) -> Self {
        Self {
            nx,
            ny,
            nz,
            h,
            tensors,
            sides,
        }
    }

    /// Solves the problem with a tight tolerance.
    pub fn solve(&self) -> Result<Solution3, SolveError3> {
        self.solve_with_tolerance(1e-12, 40 * self.nx * self.ny * self.nz + 200)
    }

    /// Solves the problem, returning a non-converged error rather than a
    /// silently wrong field.
    pub fn solve_with_tolerance(
        &self,
        tolerance: f64,
        max_iter: usize,
    ) -> Result<Solution3, SolveError3> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 || !self.h.is_finite() || self.h <= 0.0 {
            return Err(SolveError3::Degenerate);
        }
        assert_eq!(
            self.tensors.len(),
            self.nx * self.ny * self.nz,
            "one tensor per cell"
        );
        self.check_edge(&self.sides.west, self.ny * self.nz)?;
        self.check_edge(&self.sides.east, self.ny * self.nz)?;
        self.check_edge(&self.sides.south, self.nx * self.nz)?;
        self.check_edge(&self.sides.north, self.nx * self.nz)?;
        self.check_edge(&self.sides.bottom, self.nx * self.ny)?;
        self.check_edge(&self.sides.top, self.nx * self.ny)?;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let normal_x = |p: usize| self.tensors[p][0][0];
        let normal_y = |p: usize| self.tensors[p][1][1];
        let normal_z = |p: usize| self.tensors[p][2][2];

        let mut faces = Vec::with_capacity(3 * n);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx - 1 {
                    let p = idx(i, j, k);
                    faces.push(Face {
                        a: p,
                        b: p + 1,
                        t: harmonic(normal_x(p), normal_x(p + 1)),
                    });
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny - 1 {
                for i in 0..nx {
                    let p = idx(i, j, k);
                    faces.push(Face {
                        a: p,
                        b: p + nx,
                        t: harmonic(normal_y(p), normal_y(p + nx)),
                    });
                }
            }
        }
        for k in 0..nz - 1 {
            for j in 0..ny {
                for i in 0..nx {
                    let p = idx(i, j, k);
                    faces.push(Face {
                        a: p,
                        b: p + nx * ny,
                        t: harmonic(normal_z(p), normal_z(p + nx * ny)),
                    });
                }
            }
        }

        let mut diag = vec![0.0; n];
        let mut b = vec![0.0; n];
        for face in &faces {
            diag[face.a] += face.t;
            diag[face.b] += face.t;
        }
        let mut tie = |p: usize, t: f64, wall: f64| {
            diag[p] += t;
            b[p] += t * wall;
        };
        for k in 0..nz {
            for j in 0..ny {
                let wall_index = k * ny + j;
                let p = idx(0, j, k);
                if let Some(wall) = wall_value(&self.sides.west, wall_index) {
                    tie(p, 2.0 * normal_x(p), wall);
                }
                let p = idx(nx - 1, j, k);
                if let Some(wall) = wall_value(&self.sides.east, wall_index) {
                    tie(p, 2.0 * normal_x(p), wall);
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                let wall_index = k * nx + i;
                let p = idx(i, 0, k);
                if let Some(wall) = wall_value(&self.sides.south, wall_index) {
                    tie(p, 2.0 * normal_y(p), wall);
                }
                let p = idx(i, ny - 1, k);
                if let Some(wall) = wall_value(&self.sides.north, wall_index) {
                    tie(p, 2.0 * normal_y(p), wall);
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let wall_index = j * nx + i;
                let p = idx(i, j, 0);
                if let Some(wall) = wall_value(&self.sides.bottom, wall_index) {
                    tie(p, 2.0 * normal_z(p), wall);
                }
                let p = idx(i, j, nz - 1);
                if let Some(wall) = wall_value(&self.sides.top, wall_index) {
                    tie(p, 2.0 * normal_z(p), wall);
                }
            }
        }

        let (x, report) = cg(
            n,
            |u: &[f64], out: &mut [f64]| {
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
            return Err(SolveError3::NotConverged(report));
        }
        Ok(Solution3 {
            nx,
            ny,
            nz,
            h: self.h,
            values: x,
        })
    }

    fn check_edge(&self, edge: &Edge, expected: usize) -> Result<(), SolveError3> {
        if let Edge::Wall(values) = edge
            && values.len() != expected
        {
            return Err(SolveError3::EdgeLength {
                supplied: values.len(),
                required: expected,
            });
        }
        Ok(())
    }
}

fn wall_value(edge: &Edge, index: usize) -> Option<f64> {
    match edge {
        Edge::Neumann => None,
        Edge::Dirichlet(v) => Some(*v),
        Edge::Wall(values) => Some(values[index]),
    }
}

/// Harmonic mean of two positive conductivities.
pub fn harmonic(a: f64, b: f64) -> f64 {
    2.0 * a * b / (a + b)
}

/// Convenience: an isotropic 3D steady problem from a fine field.
pub struct IsotropicProblem3 {
    tensors: Vec<Tensor3>,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl IsotropicProblem3 {
    /// Builds `K = k I` per cell for a 3D fine field.
    pub fn new(k: &FineField3D) -> Self {
        Self {
            tensors: k.values().iter().map(|&v| isotropic3(v)).collect(),
            nx: k.nx(),
            ny: k.ny(),
            nz: k.nz(),
        }
    }

    /// Solves with the provided sides over a unit-spacing box.
    pub fn solve(&self, sides: Sides3) -> Result<Solution3, SolveError3> {
        let h = 1.0 / self.nx as f64;
        Steady3::new(self.nx, self.ny, self.nz, h, &self.tensors, sides).solve()
    }
}

/// Flux density through the east face predicted by a tensor and gradient.
pub fn east_flux3(k: &Tensor3, g: [f64; 3]) -> f64 {
    mul_vec3(k, g)[0]
}

/// Flux density through the north face predicted by a tensor and gradient.
pub fn north_flux3(k: &Tensor3, g: [f64; 3]) -> f64 {
    mul_vec3(k, g)[1]
}

/// Flux density through the top face predicted by a tensor and gradient.
pub fn top_flux3(k: &Tensor3, g: [f64; 3]) -> f64 {
    mul_vec3(k, g)[2]
}

/// Relative L2 error of a 3D coarse field against a fine reference, using
/// cell averages of the fine solution over each coarse cell.
pub fn relative_l2_3d(coarse: &Solution3, fine: &Solution3, ratio: usize) -> f64 {
    let (nx, ny, nz) = (coarse.nx(), coarse.ny(), coarse.nz());
    let mut num = 0.0;
    let mut den = 0.0;
    let mut mean = 0.0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                mean += fine.mean_block(i * ratio, j * ratio, k * ratio, ratio, ratio, ratio);
            }
        }
    }
    mean /= (nx * ny * nz) as f64;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let reference =
                    fine.mean_block(i * ratio, j * ratio, k * ratio, ratio, ratio, ratio);
                let d = coarse.at(i, j, k) - reference;
                num += d * d;
                let dm = reference - mean;
                den += dm * dm;
            }
        }
    }
    (num / den).sqrt()
}

#[test]
fn gradient_is_zero_only_along_singleton_axes() {
    let field = Solution3 {
        nx: 1,
        ny: 2,
        nz: 1,
        h: 0.5,
        values: vec![1., 2.],
    };
    assert_eq!(field.gradient(0, 1, 0), [0., 2., 0.]);
}
