// Boundary indexing shared by both 3D transport and balance kernels.

fn slot(x: i32, y: i32, z: i32) -> u32 {
    return ((u32(z) + 1u) * params.shape.y + (u32(y) + 1u)) * params.shape.x + (u32(x) + 1u);
}

fn to_ds(value: vec2<f32>) -> Ds {
    return Ds(value.x, value.y);
}

const BC_NEUMANN: u32 = 0u;
const BC_DIRICHLET: u32 = 1u;
const BC_PERIODIC: u32 = 2u;

fn wrap(index: i32, count: i32) -> i32 {
    let m = index % count;
    if (m < 0) {
        return m + count;
    }
    return m;
}

// Mirrors `resolve` in physis-discir's 3D field: a ghost index stays in
// `-1..=count`, and an index outside that range wraps only when that side is
// periodic.
fn resolve_axis(index: i32, count: i32, low: u32, high: u32) -> i32 {
    if (index == -1 && low == BC_PERIODIC) {
        return count - 1;
    }
    if (index == count && high == BC_PERIODIC) {
        return 0;
    }
    if (index >= -1 && index <= count) {
        return index;
    }
    if (index < 0) {
        if (low == BC_PERIODIC) {
            return wrap(index, count);
        }
        return -1;
    }
    if (high == BC_PERIODIC) {
        return wrap(index, count);
    }
    return count;
}

fn wall_left() -> Ds {
    return Ds(params.wall_x.x, params.wall_x.y);
}

fn wall_right() -> Ds {
    return Ds(params.wall_x.z, params.wall_x.w);
}

fn wall_bottom() -> Ds {
    return Ds(params.wall_y.x, params.wall_y.y);
}

fn wall_top() -> Ds {
    return Ds(params.wall_y.z, params.wall_y.w);
}

fn wall_back() -> Ds {
    return Ds(params.wall_z.x, params.wall_z.y);
}

fn wall_front() -> Ds {
    return Ds(params.wall_z.z, params.wall_z.w);
}

// Material properties wrap with the state on periodic sides. At a physical
// wall the material extends to the face even when the state is Dirichlet.
// Unlike the second-order state reconstruction, face materials only ever
// sample a single ghost layer, so wrapping needs no modulo operation.
fn material_index(index: i32, count: i32, low: u32, high: u32) -> i32 {
    let first = select(0, count - 1, low == BC_PERIODIC);
    let last = select(count - 1, 0, high == BC_PERIODIC);
    return select(select(index, first, index < 0), last, index >= count);
}

fn material_slot(x: i32, y: i32, z: i32) -> u32 {
    let nx = i32(params.dims.x);
    let ny = i32(params.dims.y);
    let nz = i32(params.dims.z);
    return slot(
        material_index(x, nx, params.bc_xy.x, params.bc_xy.y),
        material_index(y, ny, params.bc_xy.z, params.bc_xy.w),
        material_index(z, nz, params.bc_z.x, params.bc_z.y),
    );
}

fn capacity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(capacity[material_slot(x, y, z)]);
}

fn conductivity_at(x: i32, y: i32, z: i32) -> Ds {
    return to_ds(conductivity[material_slot(x, y, z)]);
}

// The value carried through a prescribed-value wall by flow entering the
// domain is the wall value itself, not the mirror ghost. `upstream` is true for
// a non-negative speed. Elsewhere the reconstructed `phi` stands.
fn inlet_x(phi: Ds, i: i32, upstream: bool) -> Ds {
    if (i == 0 && upstream && params.bc_xy.x == BC_DIRICHLET) {
        return wall_left();
    }
    if (i == i32(params.dims.x) && !upstream && params.bc_xy.y == BC_DIRICHLET) {
        return wall_right();
    }
    return phi;
}

fn inlet_y(phi: Ds, j: i32, upstream: bool) -> Ds {
    if (j == 0 && upstream && params.bc_xy.z == BC_DIRICHLET) {
        return wall_bottom();
    }
    if (j == i32(params.dims.y) && !upstream && params.bc_xy.w == BC_DIRICHLET) {
        return wall_top();
    }
    return phi;
}

fn inlet_z(phi: Ds, k: i32, upstream: bool) -> Ds {
    if (k == 0 && upstream && params.bc_z.x == BC_DIRICHLET) {
        return wall_back();
    }
    if (k == i32(params.dims.z) && !upstream && params.bc_z.y == BC_DIRICHLET) {
        return wall_front();
    }
    return phi;
}
