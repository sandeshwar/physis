//! Cell- and face-centred 3D fields plus the finite-volume operators.
//!
//! This is the three-dimensional twin of [`crate::field`]. A [`Field3D`] holds
//! `N` components per sample with one ghost layer on all six sides; `N = 1` is
//! a scalar ([`Scalar3D`]) and `N = 3` a vector ([`Vector3D`]). Operators use
//! the 7-point stencil that the composition of a face gradient and a face
//! divergence produces:
//!
//! - [`Scalar3D::gradient`] maps cell centres to the three face families,
//! - [`FaceVector3D::divergence`] maps faces back to cell centres,
//! - [`Scalar3D::laplacian`] composes the two,
//! - [`Scalar3D::advect_upwind`] is the conservative upwind advection operator,
//! - [`Vector3D::dot`] is the pointwise dot product.
//!
//! Ghost values obey exactly the 2D conventions: Neumann copies the adjacent
//! interior sample, Dirichlet places the wall on the boundary face
//! (`2w - interior` for cell centres, `w` for faces), and periodic wraps to the
//! opposite side.

use crate::grid::Bc;
use crate::grid3d::{Bounds3D, Grid3D, Location3D};
use crate::kahan::KahanSum;

/// A field of `N`-component samples on a [`Grid3D`].
///
/// Storage is padded with one ghost layer on every side, indexed from `-1` to
/// the number of valid samples. The ghost layer is filled by
/// [`Field3D::apply_boundary`] from the field's [`Bounds3D`].
#[derive(Clone, Debug, PartialEq)]
pub struct Field3D<const N: usize> {
    grid: Grid3D,
    location: Location3D,
    bounds: Bounds3D,
    stride_x: usize,
    stride_z: usize,
    values: Vec<[f64; N]>,
}

/// A scalar field on cell centres or faces.
pub type Scalar3D = Field3D<1>;
/// A three-component vector field on cell centres.
pub type Vector3D = Field3D<3>;

impl<const N: usize> Field3D<N> {
    /// Allocates a zero field on `grid` sampled at `location`.
    pub fn new(grid: Grid3D, location: Location3D) -> Self {
        let (width, height, depth) = location.extents(grid.nx(), grid.ny(), grid.nz());
        let stride_x = width + 2;
        let stride_z = stride_x * (height + 2);
        Self {
            stride_x,
            stride_z,
            values: vec![[0.0; N]; stride_z * (depth + 2)],
            grid,
            location,
            bounds: Bounds3D::default(),
        }
    }

    /// Number of valid samples along each axis.
    pub fn extents(&self) -> (usize, usize, usize) {
        self.location
            .extents(self.grid.nx(), self.grid.ny(), self.grid.nz())
    }

    /// The grid this field is sampled on.
    pub fn grid(&self) -> &Grid3D {
        &self.grid
    }

    /// Where the samples live.
    pub fn location(&self) -> Location3D {
        self.location
    }

    /// Boundary conditions used to fill the ghost layer.
    pub fn bounds(&self) -> Bounds3D {
        self.bounds
    }

    /// Replaces the boundary conditions and refills the ghost layer.
    pub fn set_bounds(&mut self, bounds: Bounds3D) {
        self.bounds = bounds;
        self.apply_boundary();
    }

    /// Whether this field shares a grid shape with `grid`.
    pub fn on_grid(&self, grid: &Grid3D) -> bool {
        self.grid == *grid
    }

    /// Sample at `(i, j, k)`, resolving indices outside the valid range.
    ///
    /// Ghost indices in `-1..=n` return the ghost layer. Periodic directions
    /// wrap, other directions clamp into the ghost ring.
    pub fn get(&self, i: isize, j: isize, k: isize) -> [f64; N] {
        let (nx, ny, nz) = self.extents();
        let i = resolve(i, nx, self.bounds.left, self.bounds.right);
        let j = resolve(j, ny, self.bounds.bottom, self.bounds.top);
        let k = resolve(k, nz, self.bounds.back, self.bounds.front);
        self.raw(i, j, k)
    }

    /// Writes interior sample `(i, j, k)`; out-of-range writes are ignored.
    pub fn set(&mut self, i: usize, j: usize, k: usize, value: [f64; N]) {
        let (nx, ny, nz) = self.extents();
        if i < nx && j < ny && k < nz {
            self.raw_set(i as isize, j as isize, k as isize, value);
        }
    }

    /// Overwrites every interior sample with `value`.
    pub fn fill(&mut self, value: [f64; N]) {
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    self.raw_set(i as isize, j as isize, k as isize, value);
                }
            }
        }
    }

    /// Fills the ghost layer from the boundary conditions.
    pub fn apply_boundary(&mut self) {
        let (nx, ny, nz) = self.extents();
        let bounds = self.bounds;
        let is_cell = self.location == Location3D::Cell;
        let (nx, ny, nz) = (nx as isize, ny as isize, nz as isize);

        for k in 0..nz {
            for j in 0..ny {
                for (ghost, bc) in [(-1, bounds.left), (nx, bounds.right)] {
                    let interior = self.raw(if ghost < 0 { 0 } else { nx - 1 }, j, k);
                    let opposite = self.raw(if ghost < 0 { nx - 1 } else { 0 }, j, k);
                    self.raw_set(ghost, j, k, ghost_value(bc, interior, opposite, is_cell));
                }
            }
        }
        for k in 0..nz {
            for i in -1..=nx {
                for (ghost, bc) in [(-1, bounds.bottom), (ny, bounds.top)] {
                    let interior = self.raw(i, if ghost < 0 { 0 } else { ny - 1 }, k);
                    let opposite = self.raw(i, if ghost < 0 { ny - 1 } else { 0 }, k);
                    self.raw_set(i, ghost, k, ghost_value(bc, interior, opposite, is_cell));
                }
            }
        }
        for j in -1..=ny {
            for i in -1..=nx {
                for (ghost, bc) in [(-1, bounds.back), (nz, bounds.front)] {
                    let interior = self.raw(i, j, if ghost < 0 { 0 } else { nz - 1 });
                    let opposite = self.raw(i, j, if ghost < 0 { nz - 1 } else { 0 });
                    self.raw_set(i, j, ghost, ghost_value(bc, interior, opposite, is_cell));
                }
            }
        }
    }

    /// Iterates over interior samples.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let (nx, ny, nz) = self.extents();
        (0..nz).flat_map(move |k| (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j, k))))
    }

    /// Largest absolute component over the interior, or infinity if any
    /// sample is non-finite. A NaN must not disappear from a CFL reduction.
    pub fn max_abs(&self) -> f64 {
        let mut max: f64 = 0.0;
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    for value in self.raw(i as isize, j as isize, k as isize) {
                        if !value.is_finite() {
                            return f64::INFINITY;
                        }
                        max = max.max(value.abs());
                    }
                }
            }
        }
        max
    }

    /// Component-wise sum of `self + scale * other` over the interior.
    pub fn axpy(&mut self, scale: f64, other: &Self) {
        assert_eq!(self.extents(), other.extents(), "field shapes differ");
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (a, b) = (
                        self.raw(i as isize, j as isize, k as isize),
                        other.raw(i as isize, j as isize, k as isize),
                    );
                    let mut out = [0.0; N];
                    for component in 0..N {
                        out[component] = a[component] + scale * b[component];
                    }
                    self.raw_set(i as isize, j as isize, k as isize, out);
                }
            }
        }
    }

    fn raw(&self, i: isize, j: isize, k: isize) -> [f64; N] {
        self.values
            [(i + 1) as usize + (j + 1) as usize * self.stride_x + (k + 1) as usize * self.stride_z]
    }

    fn raw_set(&mut self, i: isize, j: isize, k: isize, value: [f64; N]) {
        let slot =
            (i + 1) as usize + (j + 1) as usize * self.stride_x + (k + 1) as usize * self.stride_z;
        self.values[slot] = value;
    }
}

impl Field3D<1> {
    /// Scalar field of zeros on cell centres.
    pub fn cell(grid: Grid3D) -> Self {
        Self::new(grid, Location3D::Cell)
    }

    /// Scalar field of zeros on `x` faces.
    pub fn x_face(grid: Grid3D) -> Self {
        Self::new(grid, Location3D::XFace)
    }

    /// Scalar field of zeros on `y` faces.
    pub fn y_face(grid: Grid3D) -> Self {
        Self::new(grid, Location3D::YFace)
    }

    /// Scalar field of zeros on `z` faces.
    pub fn z_face(grid: Grid3D) -> Self {
        Self::new(grid, Location3D::ZFace)
    }

    /// Scalar field with every sample set to `value`.
    pub fn constant(grid: Grid3D, location: Location3D, value: f64) -> Self {
        let mut field = Self::new(grid, location);
        field.fill([value]);
        field
    }

    /// Scalar field built from a function of the sample centre.
    ///
    /// As in 2D the sample coordinates are the cell-centre coordinates for
    /// every location, so a face field evaluated from the same function agrees
    /// with the cell values it is derived from.
    pub fn from_fn(
        grid: Grid3D,
        location: Location3D,
        mut f: impl FnMut(f64, f64, f64) -> f64,
    ) -> Self {
        let mut field = Self::new(grid.clone(), location);
        let (nx, ny, nz) = field.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let [x, y, z] = grid.cell_center(i, j, k);
                    field.raw_set(i as isize, j as isize, k as isize, [f(x, y, z)]);
                }
            }
        }
        field
    }

    /// Scalar sample at `(i, j, k)`.
    pub fn value(&self, i: isize, j: isize, k: isize) -> f64 {
        self.get(i, j, k)[0]
    }

    /// Writes a scalar interior sample.
    pub fn set_value(&mut self, i: usize, j: usize, k: usize, value: f64) {
        self.set(i, j, k, [value]);
    }

    /// `self + scale * other` on the interior, keeping the ghost layer valid.
    pub fn plus_scaled(&self, scale: f64, other: &Self) -> Self {
        let mut out = self.clone();
        out.axpy(scale, other);
        out.apply_boundary();
        out
    }

    /// Integral over the domain, `sum(value * volume)`, with Kahan summation.
    pub fn volume_integral(&self) -> f64 {
        let mut sum = KahanSum::new();
        let volume = self.grid.volume();
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    sum.add(self.raw(i as isize, j as isize, k as isize)[0] * volume);
                }
            }
        }
        sum.value()
    }

    /// Cell-centre gradient, returning the normal component on each face.
    pub fn gradient(&self) -> FaceVector3D {
        let grid = self.grid.clone();
        let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
        let mut sample = self.clone();
        sample.apply_boundary();
        let mut gx = Scalar3D::x_face(grid.clone());
        let mut gy = Scalar3D::y_face(grid.clone());
        let mut gz = Scalar3D::z_face(grid);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let value = (sample.value(i as isize, j as isize, k as isize)
                        - sample.value(i as isize - 1, j as isize, k as isize))
                        / gx.grid.dx();
                    gx.set(i, j, k, [value]);
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let value = (sample.value(i as isize, j as isize, k as isize)
                        - sample.value(i as isize, j as isize - 1, k as isize))
                        / gy.grid.dy();
                    gy.set(i, j, k, [value]);
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let value = (sample.value(i as isize, j as isize, k as isize)
                        - sample.value(i as isize, j as isize, k as isize - 1))
                        / gz.grid.dz();
                    gz.set(i, j, k, [value]);
                }
            }
        }
        gx.set_bounds(self.bounds);
        gy.set_bounds(self.bounds);
        gz.set_bounds(self.bounds);
        FaceVector3D {
            x: gx,
            y: gy,
            z: gz,
        }
    }

    /// Laplacian at cell centres, the 7-point stencil.
    pub fn laplacian(&self) -> Self {
        self.gradient().divergence()
    }

    /// Conservative upwind advection, `-div(u * phi)`.
    ///
    /// The upstream cell is selected per face from the sign of the normal
    /// velocity, so the discrete divergence telescopes across faces.
    pub fn advect_upwind(&self, velocity: &FaceVector3D) -> Self {
        let grid = self.grid.clone();
        let mut sample = self.clone();
        sample.apply_boundary();
        let mut speed = velocity.clone();
        speed.apply_boundary();
        let mut flux = FaceVector3D {
            x: Scalar3D::x_face(grid.clone()),
            y: Scalar3D::y_face(grid.clone()),
            z: Scalar3D::z_face(grid.clone()),
        };
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..=grid.nx() {
                    let normal = speed.x.value(i as isize, j as isize, k as isize);
                    let upstream = if normal >= 0.0 {
                        sample.value(i as isize - 1, j as isize, k as isize)
                    } else {
                        sample.value(i as isize, j as isize, k as isize)
                    };
                    flux.x.set(i, j, k, [normal * upstream]);
                }
            }
        }
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    let normal = speed.y.value(i as isize, j as isize, k as isize);
                    let upstream = if normal >= 0.0 {
                        sample.value(i as isize, j as isize - 1, k as isize)
                    } else {
                        sample.value(i as isize, j as isize, k as isize)
                    };
                    flux.y.set(i, j, k, [normal * upstream]);
                }
            }
        }
        for k in 0..=grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let normal = speed.z.value(i as isize, j as isize, k as isize);
                    let upstream = if normal >= 0.0 {
                        sample.value(i as isize, j as isize, k as isize - 1)
                    } else {
                        sample.value(i as isize, j as isize, k as isize)
                    };
                    flux.z.set(i, j, k, [normal * upstream]);
                }
            }
        }
        let mut out = flux.divergence();
        for value in &mut out.values {
            value[0] = -value[0];
        }
        out.set_bounds(self.bounds);
        out
    }
}

impl Field3D<3> {
    /// Vector field of zeros on cell centres.
    pub fn vector_cell(grid: Grid3D) -> Self {
        Self::new(grid, Location3D::Cell)
    }

    /// Component `k` (`0 = x`, `1 = y`, `2 = z`) as a scalar field.
    pub fn component(&self, component: usize) -> Scalar3D {
        assert!(component < 3, "component index out of range");
        let mut out = Scalar3D::cell(self.grid.clone());
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    out.raw_set(
                        i as isize,
                        j as isize,
                        k as isize,
                        [self.raw(i as isize, j as isize, k as isize)[component]],
                    );
                }
            }
        }
        out.set_bounds(self.bounds);
        out
    }

    /// Pointwise dot product with another vector field.
    pub fn dot(&self, other: &Self) -> Scalar3D {
        assert_eq!(self.extents(), other.extents(), "field shapes differ");
        let mut out = Scalar3D::cell(self.grid.clone());
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (a, b) = (
                        self.raw(i as isize, j as isize, k as isize),
                        other.raw(i as isize, j as isize, k as isize),
                    );
                    out.raw_set(
                        i as isize,
                        j as isize,
                        k as isize,
                        [a[0] * b[0] + a[1] * b[1] + a[2] * b[2]],
                    );
                }
            }
        }
        out.set_bounds(self.bounds);
        out
    }

    /// Pointwise Euclidean norm.
    pub fn magnitude(&self) -> Scalar3D {
        let mut out = Scalar3D::cell(self.grid.clone());
        let (nx, ny, nz) = self.extents();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let a = self.raw(i as isize, j as isize, k as isize);
                    out.raw_set(
                        i as isize,
                        j as isize,
                        k as isize,
                        [a[0].hypot(a[1]).hypot(a[2])],
                    );
                }
            }
        }
        out.set_bounds(self.bounds);
        out
    }
}

/// A vector stored by its face-normal components: `(u_x, u_y, u_z)`.
///
/// This is the staggered velocity layout a finite-volume solver expects: the
/// `x` component lives on `x` faces, `y` on `y` faces and `z` on `z` faces.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceVector3D {
    /// Component normal to `x` faces.
    pub x: Scalar3D,
    /// Component normal to `y` faces.
    pub y: Scalar3D,
    /// Component normal to `z` faces.
    pub z: Scalar3D,
}

impl FaceVector3D {
    /// Zero velocity on `grid`.
    pub fn zero(grid: &Grid3D) -> Self {
        Self {
            x: Scalar3D::x_face(grid.clone()),
            y: Scalar3D::y_face(grid.clone()),
            z: Scalar3D::z_face(grid.clone()),
        }
    }

    /// Spatially uniform velocity.
    pub fn uniform(grid: &Grid3D, velocity: [f64; 3]) -> Self {
        Self {
            x: Scalar3D::constant(grid.clone(), Location3D::XFace, velocity[0]),
            y: Scalar3D::constant(grid.clone(), Location3D::YFace, velocity[1]),
            z: Scalar3D::constant(grid.clone(), Location3D::ZFace, velocity[2]),
        }
    }

    /// Applies the same boundary conditions to all three components.
    pub fn set_bounds(&mut self, bounds: Bounds3D) {
        self.x.set_bounds(bounds);
        self.y.set_bounds(bounds);
        self.z.set_bounds(bounds);
    }

    /// Fills ghost faces from the boundary conditions.
    pub fn apply_boundary(&mut self) {
        self.x.apply_boundary();
        self.y.apply_boundary();
        self.z.apply_boundary();
    }

    /// Face-normal speed at `x` face `(i, j, k)`.
    pub fn x_at(&self, i: isize, j: isize, k: isize) -> f64 {
        self.x.value(i, j, k)
    }

    /// Face-normal speed at `y` face `(i, j, k)`.
    pub fn y_at(&self, i: isize, j: isize, k: isize) -> f64 {
        self.y.value(i, j, k)
    }

    /// Face-normal speed at `z` face `(i, j, k)`.
    pub fn z_at(&self, i: isize, j: isize, k: isize) -> f64 {
        self.z.value(i, j, k)
    }

    /// Divergence at cell centres, `dFx/dx + dFy/dy + dFz/dz`.
    pub fn divergence(&self) -> Scalar3D {
        let grid = self.x.grid().clone();
        let mut out = Scalar3D::cell(grid.clone());
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let dudx = (self.x.value(i as isize + 1, j as isize, k as isize)
                        - self.x.value(i as isize, j as isize, k as isize))
                        / grid.dx();
                    let dvdy = (self.y.value(i as isize, j as isize + 1, k as isize)
                        - self.y.value(i as isize, j as isize, k as isize))
                        / grid.dy();
                    let dwdz = (self.z.value(i as isize, j as isize, k as isize + 1)
                        - self.z.value(i as isize, j as isize, k as isize))
                        / grid.dz();
                    out.set(i, j, k, [dudx + dvdy + dwdz]);
                }
            }
        }
        out.set_bounds(self.x.bounds());
        out
    }

    /// Largest absolute face-normal speed in the domain.
    pub fn max_speed(&self) -> f64 {
        self.x.max_abs().max(self.y.max_abs()).max(self.z.max_abs())
    }
}

fn resolve(index: isize, count: usize, low: Bc, high: Bc) -> isize {
    let count = count as isize;
    if index >= -1 && index <= count {
        return index;
    }
    let periodic = if index < 0 {
        matches!(low, Bc::Periodic)
    } else {
        matches!(high, Bc::Periodic)
    };
    if periodic {
        index.rem_euclid(count)
    } else if index < 0 {
        -1
    } else {
        count
    }
}

fn ghost_value<const N: usize>(
    bc: Bc,
    interior: [f64; N],
    opposite: [f64; N],
    is_cell: bool,
) -> [f64; N] {
    match bc {
        Bc::Neumann => interior,
        Bc::Periodic => opposite,
        Bc::Dirichlet(wall) => {
            let mut out = [0.0; N];
            for component in 0..N {
                out[component] = if is_cell {
                    2.0 * wall - interior[component]
                } else {
                    wall
                };
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FaceVector3D, Scalar3D, Vector3D};
    use crate::grid3d::{Bounds3D, Grid3D, Location3D};

    #[test]
    fn gradient_of_linear_field_is_exact() {
        let grid = Grid3D::cube(1.0, 8).unwrap();
        let field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
            2.0 * x - 3.0 * y + z
        });
        let grad = field.gradient();
        assert!((grad.x.value(4, 4, 4) - 2.0).abs() < 1e-12);
        assert!((grad.y.value(4, 4, 4) + 3.0).abs() < 1e-12);
        assert!((grad.z.value(4, 4, 4) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn divergence_of_uniform_flow_is_zero() {
        let grid = Grid3D::cube(1.0, 8).unwrap();
        let velocity = FaceVector3D::uniform(&grid, [0.5, -0.25, 0.125]);
        assert!(velocity.divergence().max_abs() < 1e-15);
    }

    #[test]
    fn laplacian_of_quadratic_is_exact() {
        let grid = Grid3D::cube(1.0, 16).unwrap();
        let field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
            x * x + y * y + z * z
        });
        let lap = field.laplacian();
        assert!((lap.value(5, 7, 9) - 6.0).abs() < 1e-12);
    }

    #[test]
    fn laplacian_matches_the_direct_seven_point_stencil() {
        let grid = Grid3D::cube(1.0, 12).unwrap();
        let field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
            (x * 3.0).sin() * (y * 2.0).cos() * (z * 1.5).sin()
        });
        let lap = field.laplacian();
        let h = grid.dx();
        let (i, j, k) = (5isize, 6isize, 7isize);
        let centre = field.value(i, j, k);
        let direct = (field.value(i + 1, j, k) - 2.0 * centre + field.value(i - 1, j, k)) / (h * h)
            + (field.value(i, j + 1, k) - 2.0 * centre + field.value(i, j - 1, k)) / (h * h)
            + (field.value(i, j, k + 1) - 2.0 * centre + field.value(i, j, k - 1)) / (h * h);
        assert!((lap.value(i, j, k) - direct).abs() < 1e-12);
    }

    #[test]
    fn upwind_advection_transports_a_constant_without_change() {
        let grid = Grid3D::cube(1.0, 10).unwrap();
        let field = Scalar3D::constant(grid.clone(), Location3D::Cell, 7.0);
        let mut velocity = FaceVector3D::uniform(&grid, [0.3, 0.1, -0.2]);
        velocity.set_bounds(Bounds3D::periodic());
        let out = field.advect_upwind(&velocity);
        assert!(out.max_abs() < 1e-14);
    }

    #[test]
    fn dirichlet_boundary_puts_the_wall_on_the_face() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        let mut field = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
        field.set_bounds(Bounds3D::dirichlet(0.0));
        let grad = field.gradient();
        // Wall at x = 0, cell centre at dx/2: the exact gradient is 8.
        assert!((grad.x.value(0, 2, 2) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn periodic_ghost_wraps_in_every_direction() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        let mut field = Scalar3D::cell(grid.clone());
        field.set_bounds(Bounds3D::periodic());
        for (i, j, k) in grid.iter_cells() {
            field.set_value(i, j, k, i as f64 + 10.0 * j as f64 + 100.0 * k as f64);
        }
        field.apply_boundary();
        assert_eq!(field.value(-1, 2, 2), 3.0 + 20.0 + 200.0);
        assert_eq!(field.value(2, -1, 2), 2.0 + 30.0 + 200.0);
        assert_eq!(field.value(2, 2, 4), 2.0 + 20.0 + 0.0);
    }

    #[test]
    fn dot_and_norm_agree() {
        let grid = Grid3D::cube(1.0, 4).unwrap();
        let mut a = Vector3D::vector_cell(grid.clone());
        let mut b = Vector3D::vector_cell(grid.clone());
        a.fill([3.0, 4.0, 0.0]);
        b.fill([1.0, -1.0, 2.0]);
        assert!((a.magnitude().value(0, 0, 0) - 5.0).abs() < 1e-15);
        assert!((a.dot(&b).value(0, 0, 0) - (-1.0)).abs() < 1e-15);
        assert!((a.component(1).value(0, 0, 0) - 4.0).abs() < 1e-15);
    }
}
