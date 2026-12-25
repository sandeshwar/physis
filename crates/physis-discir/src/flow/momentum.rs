//! Momentum operators on the staggered (MAC) grid.
//!
//! The `x` velocity lives on `x` faces (one extra sample along `x`), the `y`
//! velocity on `y` faces. Viscous diffusion is applied with explicit
//! three-point stencils; the transverse direction is cell-centred, so a
//! no-slip wall half a cell away uses the mirrored ghost `u(-1) = -u(0)`, which
//! is the standard second-order finite-volume closure for a Dirichlet value on
//! the boundary face.
//!
//! The nonlinear term reuses the crate's tested upwind reconstruction: the
//! face velocity is averaged to cell centres, the flux-form
//! [`Scalar2D::advect_upwind`] operator produces the cell-centred advective
//! tendency `-div(u φ)`, and that tendency is interpolated back to the faces.

use crate::field::{FaceVector2D, Scalar2D};
use crate::grid::{Bc, Bounds, Grid2D};

use super::{FlowBc, FlowBounds};

/// Cell-centred boundary conditions: a no-slip wall becomes a zero-gradient
/// (mirror) cell ghost, a periodic side wraps.
pub(crate) fn cell_bounds(bounds: FlowBounds) -> Bounds {
    let map = |side: FlowBc| match side {
        FlowBc::NoSlip => Bc::Neumann,
        FlowBc::Periodic => Bc::Periodic,
    };
    Bounds {
        left: map(bounds.left),
        right: map(bounds.right),
        bottom: map(bounds.bottom),
        top: map(bounds.top),
    }
}

/// Wall motion passed alongside the boundary layout: the domain bounds plus the
/// tangential `x` velocity of a moving top lid (zero for a stationary wall).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WallMotion {
    pub bounds: FlowBounds,
    pub lid_velocity: f64,
}

/// Velocity at `x` face `(i, j)`, resolving the staggered boundary conditions.
///
/// `i` runs over the stored faces `0..=nx`, `j` over the cell-centred `y`
/// samples `0..ny`. Outside that range the wall or the periodic wrap is applied
/// logically, without touching the ghost layer of the field.
pub(crate) fn u_at(u: &Scalar2D, grid: &Grid2D, walls: WallMotion, i: isize, j: isize) -> f64 {
    let bounds = walls.bounds;
    let nx = grid.nx() as isize;
    let ny = grid.ny() as isize;
    let jj = if j < 0 {
        match bounds.bottom {
            FlowBc::Periodic => j + ny,
            FlowBc::NoSlip => return -u_at(u, grid, walls, i, 0),
        }
    } else if j >= ny {
        match bounds.top {
            FlowBc::Periodic => j - ny,
            FlowBc::NoSlip => return 2.0 * walls.lid_velocity - u_at(u, grid, walls, i, ny - 1),
        }
    } else {
        j
    };
    let ii = if i < 0 {
        match bounds.left {
            FlowBc::Periodic => ((i % nx) + nx) % nx,
            FlowBc::NoSlip => return 0.0,
        }
    } else if i > nx {
        match bounds.right {
            FlowBc::Periodic => i % nx,
            FlowBc::NoSlip => return 0.0,
        }
    } else {
        i
    };
    u.value(ii, jj)
}

/// Velocity at `y` face `(i, j)`, resolving the staggered boundary conditions.
pub(crate) fn v_at(v: &Scalar2D, grid: &Grid2D, bounds: FlowBounds, i: isize, j: isize) -> f64 {
    let nx = grid.nx() as isize;
    let ny = grid.ny() as isize;
    let ii = if i < 0 {
        match bounds.left {
            FlowBc::Periodic => i + nx,
            FlowBc::NoSlip => return -v_at(v, grid, bounds, 0, j),
        }
    } else if i >= nx {
        match bounds.right {
            FlowBc::Periodic => i - nx,
            FlowBc::NoSlip => return -v_at(v, grid, bounds, nx - 1, j),
        }
    } else {
        i
    };
    let jj = if j < 0 {
        match bounds.bottom {
            FlowBc::Periodic => ((j % ny) + ny) % ny,
            FlowBc::NoSlip => return 0.0,
        }
    } else if j > ny {
        match bounds.top {
            FlowBc::Periodic => j % ny,
            FlowBc::NoSlip => return 0.0,
        }
    } else {
        j
    };
    v.value(ii, jj)
}

/// Vanishes the wall-normal velocity on no-slip sides and ties the duplicated
/// periodic faces together.
pub(crate) fn enforce_velocity_bounds(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    bounds: FlowBounds,
) {
    let (nx, ny) = (grid.nx(), grid.ny());
    if bounds.left == FlowBc::NoSlip {
        for j in 0..ny {
            u.set(0, j, [0.0]);
        }
    }
    if bounds.right == FlowBc::NoSlip {
        for j in 0..ny {
            u.set(nx, j, [0.0]);
        }
    }
    if bounds.left == FlowBc::Periodic && bounds.right == FlowBc::Periodic {
        for j in 0..ny {
            let val = u.value(0, j as isize);
            u.set(nx, j, [val]);
        }
    }
    if bounds.bottom == FlowBc::NoSlip {
        for i in 0..nx {
            v.set(i, 0, [0.0]);
        }
    }
    if bounds.top == FlowBc::NoSlip {
        for i in 0..nx {
            v.set(i, ny, [0.0]);
        }
    }
    if bounds.bottom == FlowBc::Periodic && bounds.top == FlowBc::Periodic {
        for i in 0..nx {
            let val = v.value(i as isize, 0);
            v.set(i, ny, [val]);
        }
    }
}

/// Faces of `u` that participate in the momentum update.
pub(crate) fn u_face_range(grid: &Grid2D, bounds: FlowBounds) -> (usize, usize) {
    if bounds.left == FlowBc::Periodic && bounds.right == FlowBc::Periodic {
        (0, grid.nx())
    } else {
        (1, grid.nx() - 1)
    }
}

/// Faces of `v` that participate in the momentum update.
pub(crate) fn v_face_range(grid: &Grid2D, bounds: FlowBounds) -> (usize, usize) {
    if bounds.bottom == FlowBc::Periodic && bounds.top == FlowBc::Periodic {
        (0, grid.ny())
    } else {
        (1, grid.ny() - 1)
    }
}

/// Discrete Laplacian of the `x` velocity on the faces it evolves, `0`
/// elsewhere (the pinned or duplicated faces).
pub(crate) fn laplacian_u(u: &Scalar2D, grid: &Grid2D, walls: WallMotion) -> Scalar2D {
    let bounds = walls.bounds;
    let ny = grid.ny();
    let (dx, dy) = (grid.dx(), grid.dy());
    let (i0, i1) = u_face_range(grid, bounds);
    let mut out = Scalar2D::x_face(grid.clone());
    for j in 0..ny {
        for i in i0..=i1 {
            let (ii, jj) = (i as isize, j as isize);
            let lap_x = (u_at(u, grid, walls, ii + 1, jj) - 2.0 * u_at(u, grid, walls, ii, jj)
                + u_at(u, grid, walls, ii - 1, jj))
                / (dx * dx);
            let lap_y = (u_at(u, grid, walls, ii, jj + 1) - 2.0 * u_at(u, grid, walls, ii, jj)
                + u_at(u, grid, walls, ii, jj - 1))
                / (dy * dy);
            out.set(i, j, [lap_x + lap_y]);
        }
    }
    out
}

/// Discrete Laplacian of the `y` velocity on the faces it evolves.
pub(crate) fn laplacian_v(v: &Scalar2D, grid: &Grid2D, bounds: FlowBounds) -> Scalar2D {
    let nx = grid.nx();
    let (dx, dy) = (grid.dx(), grid.dy());
    let (j0, j1) = v_face_range(grid, bounds);
    let mut out = Scalar2D::y_face(grid.clone());
    for j in j0..=j1 {
        for i in 0..nx {
            let (ii, jj) = (i as isize, j as isize);
            let lap_x = (v_at(v, grid, bounds, ii + 1, jj) - 2.0 * v_at(v, grid, bounds, ii, jj)
                + v_at(v, grid, bounds, ii - 1, jj))
                / (dx * dx);
            let lap_y = (v_at(v, grid, bounds, ii, jj + 1) - 2.0 * v_at(v, grid, bounds, ii, jj)
                + v_at(v, grid, bounds, ii, jj - 1))
                / (dy * dy);
            out.set(i, j, [lap_x + lap_y]);
        }
    }
    out
}

/// Cell-centred `-div(u ⊗ u)` for the two velocity components, using the
/// existing upwind reconstruction.
pub(crate) fn advective_tendency(
    u: &Scalar2D,
    v: &Scalar2D,
    grid: &Grid2D,
    walls: WallMotion,
) -> (Scalar2D, Scalar2D) {
    let bounds = walls.bounds;
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut uc = Scalar2D::cell(grid.clone());
    let mut vc = Scalar2D::cell(grid.clone());
    for j in 0..ny {
        for i in 0..nx {
            let (ii, jj) = (i as isize, j as isize);
            let centred_u = 0.5 * (u_at(u, grid, walls, ii, jj) + u_at(u, grid, walls, ii + 1, jj));
            let centred_v =
                0.5 * (v_at(v, grid, bounds, ii, jj) + v_at(v, grid, bounds, ii, jj + 1));
            uc.set_value(i, j, centred_u);
            vc.set_value(i, j, centred_v);
        }
    }
    let centre = cell_bounds(bounds);
    uc.set_bounds(centre);
    vc.set_bounds(centre);
    let mut speed = FaceVector2D {
        x: u.clone(),
        y: v.clone(),
    };
    speed.set_bounds(centre);
    let advect_u = uc.advect_upwind(&speed);
    let advect_v = vc.advect_upwind(&speed);
    (advect_u, advect_v)
}

/// Cell value with the boundary wrap (periodic) or clamp (wall) resolved
/// without relying on a previously filled ghost layer.
fn cell_sample(field: &Scalar2D, grid: &Grid2D, i: isize, j: isize) -> f64 {
    let nx = grid.nx() as isize;
    let ny = grid.ny() as isize;
    let i = if i < 0 {
        if field.bounds().left == Bc::Periodic {
            nx - 1
        } else {
            0
        }
    } else if i >= nx {
        if field.bounds().right == Bc::Periodic {
            0
        } else {
            nx - 1
        }
    } else {
        i
    };
    let j = if j < 0 {
        if field.bounds().bottom == Bc::Periodic {
            ny - 1
        } else {
            0
        }
    } else if j >= ny {
        if field.bounds().top == Bc::Periodic {
            0
        } else {
            ny - 1
        }
    } else {
        j
    };
    field.value(i, j)
}

/// Interpolates a cell-centred tendency to the `x` faces it drives.
pub(crate) fn face_interp_x(cell: &Scalar2D, grid: &Grid2D) -> Scalar2D {
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut out = Scalar2D::x_face(grid.clone());
    for j in 0..ny {
        for i in 0..=nx {
            let west = cell_sample(cell, grid, i as isize - 1, j as isize);
            let east = cell_sample(cell, grid, i as isize, j as isize);
            out.set(i, j, [0.5 * (west + east)]);
        }
    }
    out
}

/// Interpolates a cell-centred tendency to the `y` faces it drives.
pub(crate) fn face_interp_y(cell: &Scalar2D, grid: &Grid2D) -> Scalar2D {
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut out = Scalar2D::y_face(grid.clone());
    for j in 0..=ny {
        for i in 0..nx {
            let south = cell_sample(cell, grid, i as isize, j as isize - 1);
            let north = cell_sample(cell, grid, i as isize, j as isize);
            out.set(i, j, [0.5 * (south + north)]);
        }
    }
    out
}

/// Bilinear-ish average of a cell field at an `x` face.
pub(crate) fn cell_mean_x(field: &Scalar2D, grid: &Grid2D, i: isize, j: isize) -> f64 {
    let west = cell_sample(field, grid, i - 1, j);
    let east = cell_sample(field, grid, i, j);
    0.5 * (west + east)
}

/// Average of a cell field at a `y` face.
pub(crate) fn cell_mean_y(field: &Scalar2D, grid: &Grid2D, i: isize, j: isize) -> f64 {
    let south = cell_sample(field, grid, i, j - 1);
    let north = cell_sample(field, grid, i, j);
    0.5 * (south + north)
}
