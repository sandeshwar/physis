//! Momentum operators on the staggered (MAC) grid.
//!
//! The `x` velocity lives on `x` faces (one extra sample along `x`), the `y`
//! velocity on `y` faces. Viscous diffusion is applied with explicit
//! three-point stencils; the transverse direction is cell-centred, so a
//! no-slip wall half a cell away uses the mirrored ghost `u(-1) = -u(0)`, which
//! is the standard second-order finite-volume closure for a Dirichlet value on
//! the boundary face.
//!
//! The nonlinear term averages the face velocity to cell centres, applies the
//! flux-form TVD-limited second-order upwind operator (`-div(u φ)`, the same
//! limiter as the scalar transport), and interpolates that cell-centred
//! tendency back to the faces. The limiter reduces to the unlimited second-order
//! stencil on smooth monotone profiles and falls back to first order across a
//! jump, so the momentum operator cannot feed a new extremum into the flow.

use crate::field::{FaceVector2D, Scalar2D};
use crate::grid::{Bc, Bounds, Grid2D};

use super::{FlowBc, FlowBounds, InflowProfile};

/// Cell-centred boundary conditions for advected scalars: a no-slip wall, an
/// inlet or an outlet becomes a zero-gradient cell ghost, a periodic side wraps.
pub(crate) fn cell_bounds(bounds: FlowBounds) -> Bounds {
    let map = |side: FlowBc| match side {
        FlowBc::NoSlip | FlowBc::Inflow | FlowBc::Outflow => Bc::Neumann,
        FlowBc::Periodic => Bc::Periodic,
    };
    Bounds {
        left: map(bounds.left),
        right: map(bounds.right),
        bottom: map(bounds.bottom),
        top: map(bounds.top),
    }
}

/// Cell-centred boundary conditions for the pressure potential.
///
/// No-slip walls and prescribed-velocity inlets are homogeneous Neumann
/// boundaries, where the pressure correction leaves the velocity alone. An
/// outlet is a homogeneous Dirichlet (pressure outlet): the pressure gradient
/// on that face is then free to adjust the outlet flux so the projection can
/// conserve mass. Without it the Poisson problem is singular on an open
/// domain and the projected velocity retains a uniform divergence equal to the
/// net flux imbalance.
pub(crate) fn pressure_bounds(bounds: FlowBounds) -> Bounds {
    let map = |side: FlowBc| match side {
        FlowBc::NoSlip | FlowBc::Inflow => Bc::Neumann,
        FlowBc::Outflow => Bc::Dirichlet(0.0),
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
/// tangential `x` velocity of a moving top lid (zero for a stationary wall)
/// and the normal speed of any inflow side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WallMotion {
    pub bounds: FlowBounds,
    pub lid_velocity: f64,
    pub inflow_velocity: f64,
    pub inflow_profile: InflowProfile,
}

/// Normal speed of an inflow side at tangential position `s` across an extent
/// `extent`: a plug for [`InflowProfile::Uniform`], a Poiseuille parabola for
/// [`InflowProfile::Parabolic`].
fn inflow_speed(walls: WallMotion, s: f64, extent: f64) -> f64 {
    match walls.inflow_profile {
        InflowProfile::Uniform => walls.inflow_velocity,
        InflowProfile::Parabolic => {
            let normalized = s / extent;
            6.0 * walls.inflow_velocity * normalized * (1.0 - normalized)
        }
    }
}

/// Prescribed normal `x` velocity at an inlet face in cell-centred row `j`.
pub(crate) fn inflow_u(grid: &Grid2D, walls: WallMotion, j: isize) -> f64 {
    let s = (j as f64 + 0.5) * grid.dy();
    inflow_speed(walls, s, grid.dy() * grid.ny() as f64)
}

/// Prescribed normal `y` velocity at an inlet face in cell-centred column `i`.
pub(crate) fn inflow_v(grid: &Grid2D, walls: WallMotion, i: isize) -> f64 {
    let s = (i as f64 + 0.5) * grid.dx();
    inflow_speed(walls, s, grid.dx() * grid.nx() as f64)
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
            FlowBc::NoSlip | FlowBc::Inflow => return -u_at(u, grid, walls, i, 0),
            FlowBc::Outflow => return u_at(u, grid, walls, i, 0),
        }
    } else if j >= ny {
        match bounds.top {
            FlowBc::Periodic => j - ny,
            FlowBc::NoSlip => return 2.0 * walls.lid_velocity - u_at(u, grid, walls, i, ny - 1),
            FlowBc::Inflow => return -u_at(u, grid, walls, i, ny - 1),
            FlowBc::Outflow => return u_at(u, grid, walls, i, ny - 1),
        }
    } else {
        j
    };
    let ii = if i < 0 {
        match bounds.left {
            FlowBc::Periodic => ((i % nx) + nx) % nx,
            FlowBc::NoSlip => return 0.0,
            FlowBc::Inflow => return inflow_u(grid, walls, jj),
            FlowBc::Outflow => return u_at(u, grid, walls, 0, jj),
        }
    } else if i > nx {
        match bounds.right {
            FlowBc::Periodic => i % nx,
            FlowBc::NoSlip => return 0.0,
            FlowBc::Inflow => return -inflow_u(grid, walls, jj),
            FlowBc::Outflow => return u_at(u, grid, walls, nx, jj),
        }
    } else {
        i
    };
    u.value(ii, jj)
}

/// Velocity at `y` face `(i, j)`, resolving the staggered boundary conditions.
pub(crate) fn v_at(v: &Scalar2D, grid: &Grid2D, walls: WallMotion, i: isize, j: isize) -> f64 {
    let bounds = walls.bounds;
    let nx = grid.nx() as isize;
    let ny = grid.ny() as isize;
    let ii = if i < 0 {
        match bounds.left {
            FlowBc::Periodic => i + nx,
            FlowBc::NoSlip | FlowBc::Inflow => return -v_at(v, grid, walls, 0, j),
            FlowBc::Outflow => return v_at(v, grid, walls, 0, j),
        }
    } else if i >= nx {
        match bounds.right {
            FlowBc::Periodic => i - nx,
            FlowBc::NoSlip | FlowBc::Inflow => return -v_at(v, grid, walls, nx - 1, j),
            FlowBc::Outflow => return v_at(v, grid, walls, nx - 1, j),
        }
    } else {
        i
    };
    let jj = if j < 0 {
        match bounds.bottom {
            FlowBc::Periodic => ((j % ny) + ny) % ny,
            FlowBc::NoSlip | FlowBc::Outflow => return 0.0,
            FlowBc::Inflow => return inflow_v(grid, walls, ii),
        }
    } else if j > ny {
        match bounds.top {
            FlowBc::Periodic => j % ny,
            FlowBc::NoSlip | FlowBc::Outflow => return 0.0,
            FlowBc::Inflow => return -inflow_v(grid, walls, ii),
        }
    } else {
        j
    };
    v.value(ii, jj)
}

/// Vanishes the wall-normal velocity on no-slip sides, prescribes the normal
/// inflow speed, extrapolates the outlet, and ties duplicated periodic faces
/// together.
pub(crate) fn enforce_velocity_bounds(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    walls: WallMotion,
) {
    enforce_velocity_bounds_impl(u, v, grid, walls, false);
}

/// Pins no-slip walls, inlets and periodic duplicates while leaving an
/// outflow face at its stored value.
///
/// This is the boundary pass at the start of a prediction step: an outlet
/// carries the last projected value into the predictor, and the zero-gradient
/// copy is re-imposed after the predictor (before the projection). Avoiding
/// the pre-predictor overwrite keeps the stored outlet momentum continuous
/// across steps so the open-domain momentum ledger can account for boundary
/// momentum exactly.
pub(crate) fn enforce_pinned_bounds(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    walls: WallMotion,
) {
    enforce_velocity_bounds_impl(u, v, grid, walls, true);
}

fn enforce_velocity_bounds_impl(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    walls: WallMotion,
    preserve_outflow: bool,
) {
    let bounds = walls.bounds;
    let (nx, ny) = (grid.nx(), grid.ny());
    match bounds.left {
        FlowBc::NoSlip => {
            for j in 0..ny {
                u.set(0, j, [0.0]);
            }
        }
        FlowBc::Inflow => {
            for j in 0..ny {
                u.set(0, j, [inflow_u(grid, walls, j as isize)]);
            }
        }
        FlowBc::Outflow => {
            if !preserve_outflow {
                for j in 0..ny {
                    let value = u.value(1, j as isize);
                    u.set(0, j, [value]);
                }
            }
        }
        FlowBc::Periodic => {}
    }
    match bounds.right {
        FlowBc::NoSlip => {
            for j in 0..ny {
                u.set(nx, j, [0.0]);
            }
        }
        FlowBc::Inflow => {
            for j in 0..ny {
                u.set(nx, j, [-inflow_u(grid, walls, j as isize)]);
            }
        }
        FlowBc::Outflow => {
            if !preserve_outflow {
                for j in 0..ny {
                    let value = u.value(nx as isize - 1, j as isize);
                    u.set(nx, j, [value]);
                }
            }
        }
        FlowBc::Periodic => {}
    }
    if bounds.left == FlowBc::Periodic && bounds.right == FlowBc::Periodic {
        for j in 0..ny {
            let val = u.value(0, j as isize);
            u.set(nx, j, [val]);
        }
    }
    match bounds.bottom {
        FlowBc::NoSlip => {
            for i in 0..nx {
                v.set(i, 0, [0.0]);
            }
        }
        FlowBc::Inflow => {
            for i in 0..nx {
                v.set(i, 0, [inflow_v(grid, walls, i as isize)]);
            }
        }
        FlowBc::Outflow => {
            if !preserve_outflow {
                for i in 0..nx {
                    let value = v.value(i as isize, 1);
                    v.set(i, 0, [value]);
                }
            }
        }
        FlowBc::Periodic => {}
    }
    match bounds.top {
        FlowBc::NoSlip => {
            for i in 0..nx {
                v.set(i, ny, [0.0]);
            }
        }
        FlowBc::Inflow => {
            for i in 0..nx {
                v.set(i, ny, [-inflow_v(grid, walls, i as isize)]);
            }
        }
        FlowBc::Outflow => {
            if !preserve_outflow {
                for i in 0..nx {
                    let value = v.value(i as isize, ny as isize - 1);
                    v.set(i, ny, [value]);
                }
            }
        }
        FlowBc::Periodic => {}
    }
    if bounds.bottom == FlowBc::Periodic && bounds.top == FlowBc::Periodic {
        for i in 0..nx {
            let val = v.value(i as isize, 0);
            v.set(i, ny, [val]);
        }
    }
}

/// Post-projection enforcement: pins walls, inlets and periodic duplicates but
/// leaves an outflow face at the value the projection gave it.
///
/// Re-imposing a zero-gradient copy on the outlet after the projection would
/// overwrite the pressure correction there and inject a divergence in the last
/// fluid cell. The zero-gradient condition is applied before the momentum
/// predictor instead; the projection then updates the outlet face through the
/// pressure gradient of the Dirichlet pressure outlet, so the correction sets
/// the outlet flux that makes the last cell divergence-free.
pub(crate) fn enforce_projected_bounds(
    u: &mut Scalar2D,
    v: &mut Scalar2D,
    grid: &Grid2D,
    walls: WallMotion,
) {
    let bounds = walls.bounds;
    let (nx, ny) = (grid.nx(), grid.ny());
    if bounds.left == FlowBc::NoSlip {
        for j in 0..ny {
            u.set(0, j, [0.0]);
        }
    }
    if bounds.left == FlowBc::Inflow {
        for j in 0..ny {
            u.set(0, j, [inflow_u(grid, walls, j as isize)]);
        }
    }
    if bounds.right == FlowBc::NoSlip {
        for j in 0..ny {
            u.set(nx, j, [0.0]);
        }
    }
    if bounds.right == FlowBc::Inflow {
        for j in 0..ny {
            u.set(nx, j, [-inflow_u(grid, walls, j as isize)]);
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
    if bounds.bottom == FlowBc::Inflow {
        for i in 0..nx {
            v.set(i, 0, [inflow_v(grid, walls, i as isize)]);
        }
    }
    if bounds.top == FlowBc::NoSlip {
        for i in 0..nx {
            v.set(i, ny, [0.0]);
        }
    }
    if bounds.top == FlowBc::Inflow {
        for i in 0..nx {
            v.set(i, ny, [-inflow_v(grid, walls, i as isize)]);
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
pub(crate) fn laplacian_v(v: &Scalar2D, grid: &Grid2D, walls: WallMotion) -> Scalar2D {
    let bounds = walls.bounds;
    let nx = grid.nx();
    let (dx, dy) = (grid.dx(), grid.dy());
    let (j0, j1) = v_face_range(grid, bounds);
    let mut out = Scalar2D::y_face(grid.clone());
    for j in j0..=j1 {
        for i in 0..nx {
            let (ii, jj) = (i as isize, j as isize);
            let lap_x = (v_at(v, grid, walls, ii + 1, jj) - 2.0 * v_at(v, grid, walls, ii, jj)
                + v_at(v, grid, walls, ii - 1, jj))
                / (dx * dx);
            let lap_y = (v_at(v, grid, walls, ii, jj + 1) - 2.0 * v_at(v, grid, walls, ii, jj)
                + v_at(v, grid, walls, ii, jj - 1))
                / (dy * dy);
            out.set(i, j, [lap_x + lap_y]);
        }
    }
    out
}

/// Cell-centred `-div(u ⊗ u)` for the two velocity components, using the
/// TVD-limited second-order upwind reconstruction.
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
            let centred_v = 0.5 * (v_at(v, grid, walls, ii, jj) + v_at(v, grid, walls, ii, jj + 1));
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
    let inlet = |side: FlowBc, value: f64| (side == FlowBc::Inflow).then_some(value);
    // The normal velocity at an inlet is the prescribed one; the tangential
    // velocity is zero there.
    let advect_u = advect_limited(&uc, &speed, &|side, index| match side {
        Side::Left => inlet(bounds.left, inflow_u(grid, walls, index as isize)),
        Side::Right => inlet(bounds.right, -inflow_u(grid, walls, index as isize)),
        Side::Bottom => inlet(bounds.bottom, 0.0),
        Side::Top => inlet(bounds.top, 0.0),
    });
    let advect_v = advect_limited(&vc, &speed, &|side, index| match side {
        Side::Left => inlet(bounds.left, 0.0),
        Side::Right => inlet(bounds.right, 0.0),
        Side::Bottom => inlet(bounds.bottom, inflow_v(grid, walls, index as isize)),
        Side::Top => inlet(bounds.top, -inflow_v(grid, walls, index as isize)),
    });
    (advect_u, advect_v)
}

/// A side of the domain.
#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
    Bottom,
    Top,
}

/// Conservative cell-centred `-div(u phi)` with the TVD-limited second-order
/// upwind face value.
///
/// This is the same flux-divergence operator as
/// [`crate::field::Scalar2D::advect_upwind`], but the face value comes from
/// [`crate::flux::limited_upwind_face`]: a second-order reconstruction on
/// smooth monotone profiles that drops to the upstream cell across a jump. The
/// momentum face velocity is only ever a blend of adjacent values, so an
/// unlimited extrapolation here would feed a new extremum back into the
/// buoyancy-driven flow.
///
/// `inlet` gives the value prescribed on a side at a tangential index, or
/// `None` where the side is not an inlet. Flow entering there carries that
/// value, and the ghost behind it puts the value on the face. Using the first
/// cell's own value instead removes the advection from that cell.
fn advect_limited(
    field: &Scalar2D,
    velocity: &FaceVector2D,
    inlet: &dyn Fn(Side, usize) -> Option<f64>,
) -> Scalar2D {
    let grid = field.grid().clone();
    let mut sample = field.clone();
    sample.apply_boundary();
    let mut speed = velocity.clone();
    speed.apply_boundary();
    let (nx, ny) = (grid.nx() as isize, grid.ny() as isize);
    let at = |cell: (isize, isize)| {
        let side = if cell.0 < 0 {
            Some((Side::Left, cell.1, (0, cell.1)))
        } else if cell.0 >= nx {
            Some((Side::Right, cell.1, (nx - 1, cell.1)))
        } else if cell.1 < 0 {
            Some((Side::Bottom, cell.0, (cell.0, 0)))
        } else if cell.1 >= ny {
            Some((Side::Top, cell.0, (cell.0, ny - 1)))
        } else {
            None
        };
        match side.and_then(|(side, index, first)| Some((inlet(side, index as usize)?, first))) {
            Some((value, first)) => 2.0 * value - sample.value(first.0, first.1),
            None => sample.value(cell.0, cell.1),
        }
    };
    // The prescribed value for flow entering through the low or high side.
    let entering = |low: Side, high: Side, face: usize, count: usize, index: usize, rate: f64| {
        if face == 0 && rate >= 0.0 {
            inlet(low, index)
        } else if face == count && rate < 0.0 {
            inlet(high, index)
        } else {
            None
        }
    };
    let mut flux = FaceVector2D {
        x: Scalar2D::x_face(grid.clone()),
        y: Scalar2D::y_face(grid.clone()),
    };
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let rate = speed.x.value(i as isize, j as isize);
            let (near, far, down) = if rate >= 0.0 {
                (
                    (i as isize - 1, j as isize),
                    (i as isize - 2, j as isize),
                    (i as isize, j as isize),
                )
            } else {
                (
                    (i as isize, j as isize),
                    (i as isize + 1, j as isize),
                    (i as isize - 1, j as isize),
                )
            };
            let face = entering(Side::Left, Side::Right, i, grid.nx(), j, rate)
                .unwrap_or_else(|| crate::flux::limited_upwind_face(at(near), at(far), at(down)));
            flux.x.set(i, j, [rate * face]);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let rate = speed.y.value(i as isize, j as isize);
            let (near, far, down) = if rate >= 0.0 {
                (
                    (i as isize, j as isize - 1),
                    (i as isize, j as isize - 2),
                    (i as isize, j as isize),
                )
            } else {
                (
                    (i as isize, j as isize),
                    (i as isize, j as isize + 1),
                    (i as isize, j as isize - 1),
                )
            };
            let face = entering(Side::Bottom, Side::Top, j, grid.ny(), i, rate)
                .unwrap_or_else(|| crate::flux::limited_upwind_face(at(near), at(far), at(down)));
            flux.y.set(i, j, [rate * face]);
        }
    }
    let mut out = flux.divergence();
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            let value = -out.value(i as isize, j as isize);
            out.set_value(i, j, value);
        }
    }
    out.set_bounds(field.bounds());
    out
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
