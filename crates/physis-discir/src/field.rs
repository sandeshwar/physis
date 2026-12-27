//! Cell- and face-centred fields plus the finite-volume operators the laws use.
//!
//! [`Field2D`] stores `N` components per sample. `N = 1` gives a scalar
//! ([`Scalar2D`]) and `N = 2` a two-component vector ([`Vector2D`]). Face
//! fields reuse the same container with a [`Location`] that has one extra
//! sample along the normal direction; a face vector is therefore a pair of
//! scalar face fields ([`FaceVector2D`]).
//!
//! Operators are defined on the unstaggered grid:
//!
//! - [`Scalar2D::gradient`] maps cell centres to faces,
//! - [`FaceVector2D::divergence`] maps faces back to cell centres,
//! - [`Scalar2D::laplacian`] composes the two,
//! - [`Scalar2D::advect_upwind`] is the conservative upwind advection operator,
//! - [`Vector2D::dot`] is the pointwise dot product.

use crate::grid::{Bc, Bounds, Grid2D, Location};
use crate::kahan::KahanSum;

/// A field of `N`-component samples on a [`Grid2D`].
///
/// Storage is padded with one ghost layer on every side, indexed from `-1` to
/// the number of valid samples. The ghost layer is filled by
/// [`Field2D::apply_boundary`] from the field's [`Bounds`].
#[derive(Clone, Debug, PartialEq)]
pub struct Field2D<const N: usize> {
    grid: Grid2D,
    location: Location,
    bounds: Bounds,
    stride: usize,
    values: Vec<[f64; N]>,
}

/// A scalar field on cell centres or faces.
pub type Scalar2D = Field2D<1>;
/// A two-component vector field on cell centres.
pub type Vector2D = Field2D<2>;

impl<const N: usize> Field2D<N> {
    /// Allocates a zero field on `grid` sampled at `location`.
    pub fn new(grid: Grid2D, location: Location) -> Self {
        let (width, height) = location.extents(grid.nx(), grid.ny());
        Self {
            stride: width + 2,
            values: vec![[0.0; N]; (width + 2) * (height + 2)],
            grid,
            location,
            bounds: Bounds::default(),
        }
    }

    /// Number of valid samples along each axis.
    pub fn extents(&self) -> (usize, usize) {
        self.location.extents(self.grid.nx(), self.grid.ny())
    }

    /// The grid this field is sampled on.
    pub fn grid(&self) -> &Grid2D {
        &self.grid
    }

    /// Where the samples live.
    pub fn location(&self) -> Location {
        self.location
    }

    /// Boundary conditions used to fill the ghost layer.
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Replaces the boundary conditions and refills the ghost layer.
    pub fn set_bounds(&mut self, bounds: Bounds) {
        self.bounds = bounds;
        self.apply_boundary();
    }

    /// Whether this field shares a grid shape with `grid`.
    pub fn on_grid(&self, grid: &Grid2D) -> bool {
        self.grid == *grid
    }

    /// Sample at `(i, j)`, resolving indices outside the valid range.
    ///
    /// Ghost indices in `-1..=n` return the ghost layer. Periodic directions
    /// wrap, other directions clamp into the ghost ring.
    pub fn get(&self, i: isize, j: isize) -> [f64; N] {
        let (nx, ny) = self.extents();
        let i = resolve(i, nx, self.bounds.left, self.bounds.right);
        let j = resolve(j, ny, self.bounds.bottom, self.bounds.top);
        self.raw(i, j)
    }

    /// Writes interior sample `(i, j)`; out-of-range writes are ignored.
    pub fn set(&mut self, i: usize, j: usize, value: [f64; N]) {
        let (nx, ny) = self.extents();
        if i < nx && j < ny {
            self.raw_set(i as isize, j as isize, value);
        }
    }

    /// Overwrites every interior sample with `value`.
    pub fn fill(&mut self, value: [f64; N]) {
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                self.raw_set(i as isize, j as isize, value);
            }
        }
    }

    /// Fills the ghost layer from the boundary conditions.
    pub fn apply_boundary(&mut self) {
        let (nx, ny) = self.extents();
        let bounds = self.bounds;
        let is_cell = self.location == Location::Cell;
        let nx = nx as isize;
        let ny = ny as isize;

        for j in 0..ny {
            for (ghost, bc) in [(-1, bounds.left), (nx, bounds.right)] {
                let interior = self.raw(if ghost < 0 { 0 } else { nx - 1 }, j);
                let opposite = self.raw(if ghost < 0 { nx - 1 } else { 0 }, j);
                self.raw_set(ghost, j, ghost_value(bc, interior, opposite, is_cell));
            }
        }
        for i in -1..=nx {
            for (ghost, bc) in [(-1, bounds.bottom), (ny, bounds.top)] {
                let interior = self.raw(i, if ghost < 0 { 0 } else { ny - 1 });
                let opposite = self.raw(i, if ghost < 0 { ny - 1 } else { 0 });
                self.raw_set(i, ghost, ghost_value(bc, interior, opposite, is_cell));
            }
        }
    }

    /// Iterates over interior samples.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (nx, ny) = self.extents();
        (0..ny).flat_map(move |j| (0..nx).map(move |i| (i, j)))
    }

    /// Largest absolute component over the interior, or infinity if any
    /// sample is non-finite. A NaN must not disappear from a CFL reduction.
    pub fn max_abs(&self) -> f64 {
        let mut max: f64 = 0.0;
        for j in 0..self.extents().1 {
            for i in 0..self.extents().0 {
                for value in self.raw(i as isize, j as isize) {
                    if !value.is_finite() {
                        return f64::INFINITY;
                    }
                    max = max.max(value.abs());
                }
            }
        }
        max
    }

    /// Component-wise sum of `self + scale * other` over the interior.
    pub fn axpy(&mut self, scale: f64, other: &Self) {
        assert_eq!(self.extents(), other.extents(), "field shapes differ");
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                let (a, b) = (
                    self.raw(i as isize, j as isize),
                    other.raw(i as isize, j as isize),
                );
                let mut out = [0.0; N];
                for k in 0..N {
                    out[k] = a[k] + scale * b[k];
                }
                self.raw_set(i as isize, j as isize, out);
            }
        }
    }

    fn raw(&self, i: isize, j: isize) -> [f64; N] {
        self.values[(i + 1) as usize + (j + 1) as usize * self.stride]
    }

    fn raw_set(&mut self, i: isize, j: isize, value: [f64; N]) {
        let slot = (i + 1) as usize + (j + 1) as usize * self.stride;
        self.values[slot] = value;
    }
}

impl Field2D<1> {
    /// Scalar field of zeros on cell centres.
    pub fn cell(grid: Grid2D) -> Self {
        Self::new(grid, Location::Cell)
    }

    /// Scalar field of zeros on `x` faces.
    pub fn x_face(grid: Grid2D) -> Self {
        Self::new(grid, Location::XFace)
    }

    /// Scalar field of zeros on `y` faces.
    pub fn y_face(grid: Grid2D) -> Self {
        Self::new(grid, Location::YFace)
    }

    /// Scalar field with every sample set to `value`.
    pub fn constant(grid: Grid2D, location: Location, value: f64) -> Self {
        let mut field = Self::new(grid, location);
        field.fill([value]);
        field
    }

    /// Scalar field built from a function of the sample centre.
    pub fn from_fn(grid: Grid2D, location: Location, mut f: impl FnMut(f64, f64) -> f64) -> Self {
        let mut field = Self::new(grid.clone(), location);
        let (nx, ny) = field.extents();
        for j in 0..ny {
            for i in 0..nx {
                let x = grid.origin()[0] + (i as f64 + 0.5) * grid.dx();
                let y = grid.origin()[1] + (j as f64 + 0.5) * grid.dy();
                field.raw_set(i as isize, j as isize, [f(x, y)]);
            }
        }
        field
    }

    /// Scalar sample at `(i, j)`.
    pub fn value(&self, i: isize, j: isize) -> f64 {
        self.get(i, j)[0]
    }

    /// Writes a scalar interior sample.
    pub fn set_value(&mut self, i: usize, j: usize, value: f64) {
        self.set(i, j, [value]);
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
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                sum.add(self.raw(i as isize, j as isize)[0] * volume);
            }
        }
        sum.value()
    }

    /// Cell-centre gradient, returning the normal component on each face.
    pub fn gradient(&self) -> FaceVector2D {
        let grid = self.grid.clone();
        let (nx, ny) = (grid.nx(), grid.ny());
        let mut sample = self.clone();
        sample.apply_boundary();
        let mut gx = Scalar2D::x_face(grid.clone());
        let mut gy = Scalar2D::y_face(grid);
        for j in 0..ny {
            for i in 0..=nx {
                let value = (sample.value(i as isize, j as isize)
                    - sample.value(i as isize - 1, j as isize))
                    / gx.grid.dx();
                gx.set(i, j, [value]);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let value = (sample.value(i as isize, j as isize)
                    - sample.value(i as isize, j as isize - 1))
                    / gy.grid.dy();
                gy.set(i, j, [value]);
            }
        }
        gx.set_bounds(self.bounds);
        gy.set_bounds(self.bounds);
        FaceVector2D { x: gx, y: gy }
    }

    /// Laplacian at cell centres.
    pub fn laplacian(&self) -> Self {
        self.gradient().divergence()
    }

    /// Conservative upwind advection, `-div(u * phi)`.
    ///
    /// The upstream cell is selected per face from the sign of the normal
    /// velocity, so the discrete divergence telescopes across faces.
    pub fn advect_upwind(&self, velocity: &FaceVector2D) -> Self {
        let grid = self.grid.clone();
        let mut sample = self.clone();
        sample.apply_boundary();
        let mut speed = velocity.clone();
        speed.apply_boundary();
        let mut flux = FaceVector2D {
            x: Scalar2D::x_face(grid.clone()),
            y: Scalar2D::y_face(grid.clone()),
        };
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let speed = speed.x.value(i as isize, j as isize);
                let upstream = if speed >= 0.0 {
                    sample.value(i as isize - 1, j as isize)
                } else {
                    sample.value(i as isize, j as isize)
                };
                flux.x.set(i, j, [speed * upstream]);
            }
        }
        for j in 0..=grid.ny() {
            for i in 0..grid.nx() {
                let speed = speed.y.value(i as isize, j as isize);
                let upstream = if speed >= 0.0 {
                    sample.value(i as isize, j as isize - 1)
                } else {
                    sample.value(i as isize, j as isize)
                };
                flux.y.set(i, j, [speed * upstream]);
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

impl Field2D<2> {
    /// Vector field of zeros on cell centres.
    pub fn vector_cell(grid: Grid2D) -> Self {
        Self::new(grid, Location::Cell)
    }

    /// Component `k` of the vector field, as a scalar field.
    pub fn component(&self, k: usize) -> Scalar2D {
        assert!(k < 2, "component index out of range");
        let mut out = Scalar2D::cell(self.grid.clone());
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                out.raw_set(
                    i as isize,
                    j as isize,
                    [self.raw(i as isize, j as isize)[k]],
                );
            }
        }
        out.set_bounds(self.bounds);
        out
    }

    /// Pointwise dot product with another vector field.
    pub fn dot(&self, other: &Self) -> Scalar2D {
        assert_eq!(self.extents(), other.extents(), "field shapes differ");
        let mut out = Scalar2D::cell(self.grid.clone());
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                let (a, b) = (
                    self.raw(i as isize, j as isize),
                    other.raw(i as isize, j as isize),
                );
                out.raw_set(i as isize, j as isize, [a[0] * b[0] + a[1] * b[1]]);
            }
        }
        out.set_bounds(self.bounds);
        out
    }

    /// Pointwise Euclidean norm.
    pub fn magnitude(&self) -> Scalar2D {
        let mut out = Scalar2D::cell(self.grid.clone());
        let (nx, ny) = self.extents();
        for j in 0..ny {
            for i in 0..nx {
                let a = self.raw(i as isize, j as isize);
                out.raw_set(i as isize, j as isize, [a[0].hypot(a[1])]);
            }
        }
        out.set_bounds(self.bounds);
        out
    }
}

/// A vector stored by its face-normal components: `(u_x, u_y)`.
///
/// This is the staggered velocity layout a finite-volume solver expects: the
/// `x` component lives on `x` faces and the `y` component on `y` faces.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceVector2D {
    /// Component normal to `x` faces.
    pub x: Scalar2D,
    /// Component normal to `y` faces.
    pub y: Scalar2D,
}

impl FaceVector2D {
    /// Zero velocity on `grid`.
    pub fn zero(grid: &Grid2D) -> Self {
        Self {
            x: Scalar2D::x_face(grid.clone()),
            y: Scalar2D::y_face(grid.clone()),
        }
    }

    /// Spatially uniform velocity.
    pub fn uniform(grid: &Grid2D, velocity: [f64; 2]) -> Self {
        Self {
            x: Scalar2D::constant(grid.clone(), Location::XFace, velocity[0]),
            y: Scalar2D::constant(grid.clone(), Location::YFace, velocity[1]),
        }
    }

    /// Applies the same boundary conditions to both components.
    pub fn set_bounds(&mut self, bounds: Bounds) {
        self.x.set_bounds(bounds);
        self.y.set_bounds(bounds);
    }

    /// Fills ghost faces from the boundary conditions.
    pub fn apply_boundary(&mut self) {
        self.x.apply_boundary();
        self.y.apply_boundary();
    }

    /// Face-normal speed at `x` face `(i, j)`.
    pub fn x_at(&self, i: isize, j: isize) -> f64 {
        self.x.value(i, j)
    }

    /// Face-normal speed at `y` face `(i, j)`.
    pub fn y_at(&self, i: isize, j: isize) -> f64 {
        self.y.value(i, j)
    }

    /// Divergence at cell centres, `dFx/dx + dFy/dy`.
    pub fn divergence(&self) -> Scalar2D {
        let grid = self.x.grid().clone();
        let mut out = Scalar2D::cell(grid.clone());
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let dudx = (self.x.value(i as isize + 1, j as isize)
                    - self.x.value(i as isize, j as isize))
                    / grid.dx();
                let dvdy = (self.y.value(i as isize, j as isize + 1)
                    - self.y.value(i as isize, j as isize))
                    / grid.dy();
                out.set(i, j, [dudx + dvdy]);
            }
        }
        out.set_bounds(self.x.bounds());
        out
    }

    /// Largest absolute face-normal speed in the domain.
    pub fn max_speed(&self) -> f64 {
        self.x.max_abs().max(self.y.max_abs())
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
            for k in 0..N {
                out[k] = if is_cell {
                    2.0 * wall - interior[k]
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
    use super::{FaceVector2D, Scalar2D, Vector2D};
    use crate::grid::{Bounds, Grid2D, Location};

    #[test]
    fn gradient_of_linear_field_is_exact() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| 2.0 * x - 3.0 * y);
        let grad = field.gradient();
        assert!((grad.x.value(4, 4) - 2.0).abs() < 1e-12);
        assert!((grad.y.value(4, 4) + 3.0).abs() < 1e-12);
    }

    #[test]
    fn divergence_of_linear_flux_is_constant() {
        let grid = Grid2D::square(1.0, 8).unwrap();
        let velocity = FaceVector2D::uniform(&grid, [0.5, -0.25]);
        let div = velocity.divergence();
        assert!(div.max_abs() < 1e-15);
    }

    #[test]
    fn laplacian_of_quadratic_is_exact() {
        let grid = Grid2D::square(1.0, 16).unwrap();
        let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| x * x + y * y);
        let lap = field.laplacian();
        assert!((lap.value(5, 7) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn laplacian_matches_direct_stencil() {
        let grid = Grid2D::square(1.0, 12).unwrap();
        let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
            (x * 3.0).sin() * (y * 2.0).cos()
        });
        let lap = field.laplacian();
        let h = grid.dx();
        let i = 5;
        let j = 6;
        let direct = (field.value(i as isize + 1, j as isize)
            - 2.0 * field.value(i as isize, j as isize)
            + field.value(i as isize - 1, j as isize))
            / (h * h)
            + (field.value(i as isize, j as isize + 1) - 2.0 * field.value(i as isize, j as isize)
                + field.value(i as isize, j as isize - 1))
                / (h * h);
        assert!((lap.value(i as isize, j as isize) - direct).abs() < 1e-12);
    }

    #[test]
    fn upwind_advection_transports_a_constant_without_change() {
        let grid = Grid2D::square(1.0, 10).unwrap();
        let field = Scalar2D::constant(grid.clone(), Location::Cell, 7.0);
        let mut velocity = FaceVector2D::uniform(&grid, [0.3, 0.1]);
        velocity.set_bounds(Bounds::periodic());
        let out = field.advect_upwind(&velocity);
        assert!(out.max_abs() < 1e-14);
    }

    #[test]
    fn dirichlet_boundary_puts_the_wall_on_the_face() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let mut field = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        field.set_bounds(Bounds::dirichlet(0.0));
        let grad = field.gradient();
        // Wall at x = 0, cell centre at dx/2: the exact gradient is 8.
        assert!((grad.x.value(0, 2) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn dot_and_norm_agree() {
        let grid = Grid2D::square(1.0, 4).unwrap();
        let mut a = Vector2D::vector_cell(grid.clone());
        let mut b = Vector2D::vector_cell(grid.clone());
        a.fill([3.0, 4.0]);
        b.fill([1.0, -1.0]);
        assert!((a.magnitude().value(0, 0) - 5.0).abs() < 1e-15);
        assert!((a.dot(&b).value(0, 0) + 1.0).abs() < 1e-15);
        assert!((a.component(1).value(0, 0) - 4.0).abs() < 1e-15);
    }
}
