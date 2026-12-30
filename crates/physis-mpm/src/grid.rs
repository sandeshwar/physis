//! The background grid: `physis_discir::Grid3D` cells, MPM nodes at the corners.
//!
//! `Grid3D` is cell-centred and owns the domain `[x0, x1] × [y0, y1] × [z0, z1]`
//! with one ghost ring. MPM nodes are the cell corners of the same lattice, so a
//! grid of `nx * ny * nz` cells gives `(nx+1)(ny+1)(nz+1)` nodes at
//! `origin + (i dx, j dy, k dz)`. That keeps one convention for the domain: the
//! walls are the six faces of the same cuboid the finite-volume solver uses.
//!
//! [`NodeGrid`] holds the per-node transfer arrays. Mass is accumulated exactly
//! (see [`crate::sum`]) and finalised to `f64`; momentum and force are plain
//! sums, and their drift is reported rather than assumed.

use physis_discir::Grid3D;

/// A wall treatment on one side of the domain, applied to node velocities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wall {
    /// Nothing: this side is open and material may leave the domain.
    Open,
    /// Free-slip: the normal velocity component is zero, the tangential is kept.
    FreeSlip,
    /// No-slip: the node is stuck to the wall, all velocity components zero.
    NoSlip,
}

/// Walls on all six sides, named after the `Grid3D` faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walls {
    /// Low `x` side.
    pub left: Wall,
    /// High `x` side.
    pub right: Wall,
    /// Low `y` side.
    pub bottom: Wall,
    /// High `y` side.
    pub top: Wall,
    /// Low `z` side.
    pub back: Wall,
    /// High `z` side.
    pub front: Wall,
}

impl Walls {
    /// All sides open: a bare gravity or free-vibration experiment.
    pub fn open() -> Self {
        Self {
            left: Wall::Open,
            right: Wall::Open,
            bottom: Wall::Open,
            top: Wall::Open,
            back: Wall::Open,
            front: Wall::Open,
        }
    }

    /// A free-slip floor at the low `z` side, open elsewhere.
    pub fn floor_free_slip() -> Self {
        Self {
            back: Wall::FreeSlip,
            ..Self::open()
        }
    }

    /// Every side a no-slip wall: a body stuck in a closed box.
    pub fn boxed_no_slip() -> Self {
        Self {
            left: Wall::NoSlip,
            right: Wall::NoSlip,
            bottom: Wall::NoSlip,
            top: Wall::NoSlip,
            back: Wall::NoSlip,
            front: Wall::NoSlip,
        }
    }

    /// The wall on a face, given the face's normal axis and side.
    pub fn at(&self, axis: usize, high: bool) -> Wall {
        match (axis, high) {
            (0, false) => self.left,
            (0, true) => self.right,
            (1, false) => self.bottom,
            (1, true) => self.top,
            (2, false) => self.back,
            _ => self.front,
        }
    }
}

impl Default for Walls {
    fn default() -> Self {
        Self::open()
    }
}

/// Per-node transfer state over a `Grid3D` lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeGrid {
    geometry: Grid3D,
    nodes: usize,
    mass: Vec<f64>,
    mass_correction: Vec<f64>,
    momentum: Vec<[f64; 3]>,
    force: Vec<[f64; 3]>,
    velocity: Vec<[f64; 3]>,
}

impl NodeGrid {
    /// An empty node lattice matching `geometry`.
    pub fn new(geometry: Grid3D) -> Self {
        let nodes = geometry
            .nx()
            .checked_add(1)
            .and_then(|nx| {
                geometry
                    .ny()
                    .checked_add(1)
                    .and_then(|ny| nx.checked_mul(ny))
            })
            .and_then(|nxy| {
                geometry
                    .nz()
                    .checked_add(1)
                    .and_then(|nz| nxy.checked_mul(nz))
            })
            .expect("node count overflows usize");
        Self {
            geometry,
            nodes,
            mass: vec![0.0; nodes],
            mass_correction: vec![0.0; nodes],
            momentum: vec![[0.0; 3]; nodes],
            force: vec![[0.0; 3]; nodes],
            velocity: vec![[0.0; 3]; nodes],
        }
    }

    /// The underlying cell grid.
    pub fn geometry(&self) -> &Grid3D {
        &self.geometry
    }

    /// Nodes along `x`, one more than cells.
    pub fn nx(&self) -> usize {
        self.geometry.nx() + 1
    }

    /// Nodes along `y`.
    pub fn ny(&self) -> usize {
        self.geometry.ny() + 1
    }

    /// Nodes along `z`.
    pub fn nz(&self) -> usize {
        self.geometry.nz() + 1
    }

    /// Total number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Flat node index.
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx() * (j + self.ny() * k)
    }

    /// Position of node `(i, j, k)`.
    pub fn node_position(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let origin = self.geometry.origin();
        [
            origin[0] + i as f64 * self.geometry.dx(),
            origin[1] + j as f64 * self.geometry.dy(),
            origin[2] + k as f64 * self.geometry.dz(),
        ]
    }

    /// Position of a flat node index.
    pub fn position(&self, node: usize) -> [f64; 3] {
        let (i, j, k) = self.coords(node);
        self.node_position(i, j, k)
    }

    /// Splits a flat node index into `(i, j, k)`.
    pub fn coords(&self, node: usize) -> (usize, usize, usize) {
        let (nx, ny) = (self.nx(), self.ny());
        (node % nx, (node / nx) % ny, node / (nx * ny))
    }

    /// Node mass.
    pub fn mass(&self, node: usize) -> f64 {
        self.mass[node]
    }

    /// Node momentum.
    pub fn momentum(&self, node: usize) -> [f64; 3] {
        self.momentum[node]
    }

    /// Node velocity, valid after the grid update.
    pub fn velocity(&self, node: usize) -> [f64; 3] {
        self.velocity[node]
    }

    /// Mutable node velocity.
    pub fn velocity_mut(&mut self, node: usize) -> &mut [f64; 3] {
        &mut self.velocity[node]
    }

    /// Mutable node momentum.
    pub fn momentum_mut(&mut self, node: usize) -> &mut [f64; 3] {
        &mut self.momentum[node]
    }

    /// Node force.
    pub fn force(&self, node: usize) -> [f64; 3] {
        self.force[node]
    }

    /// Mutable node force.
    pub fn force_mut(&mut self, node: usize) -> &mut [f64; 3] {
        &mut self.force[node]
    }

    /// Clears mass, momentum, force and velocity before a scatter.
    pub fn clear(&mut self) {
        self.mass.fill(0.0);
        self.mass_correction.fill(0.0);
        self.momentum.fill([0.0; 3]);
        self.force.fill([0.0; 3]);
        self.velocity.fill([0.0; 3]);
    }

    // Keep the Neumaier correction beside the reusable node storage.
    pub(crate) fn add_mass(&mut self, node: usize, value: f64) {
        let total = &mut self.mass[node];
        let compensation = &mut self.mass_correction[node];
        let sum = *total + value;
        *compensation += if total.abs() >= value.abs() {
            (*total - sum) + value
        } else {
            (value - sum) + *total
        };
        *total = sum;
    }

    pub(crate) fn finish_mass(&mut self) -> &[f64] {
        for (mass, correction) in self.mass.iter_mut().zip(&mut self.mass_correction) {
            *mass += std::mem::take(correction);
        }
        &self.mass
    }

    /// Sets a node's mass.
    pub fn set_mass(&mut self, node: usize, value: f64) {
        self.mass[node] = value;
    }

    /// Applies the wall velocities to the boundary nodes after the grid update.
    pub fn apply_walls(&mut self, walls: &Walls) {
        let (nx, ny, nz) = (self.nx(), self.ny(), self.nz());
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let node = self.index(i, j, k);
                    let mut velocity = self.velocity[node];
                    let mut touched = false;
                    for (axis, coordinate, extent) in
                        [(0, i, nx - 1), (1, j, ny - 1), (2, k, nz - 1)]
                    {
                        if coordinate != 0 && coordinate != extent {
                            continue;
                        }
                        match walls.at(axis, coordinate == extent) {
                            Wall::Open => {}
                            Wall::FreeSlip => {
                                velocity[axis] = 0.0;
                                touched = true;
                            }
                            Wall::NoSlip => {
                                velocity = [0.0; 3];
                                touched = true;
                            }
                        }
                    }
                    if touched {
                        self.velocity[node] = velocity;
                    }
                }
            }
        }
    }

    /// Number of nodes with non-zero mass.
    pub fn occupied_nodes(&self) -> usize {
        self.mass.iter().filter(|mass| **mass > 0.0).count()
    }

    /// Sum of the transferred node masses, compensated.
    pub fn total_mass(&self) -> f64 {
        crate::sum::Kahan::sum_of(self.mass.iter().copied())
    }

    /// Sum of the transferred node momenta, component-wise compensated.
    pub fn total_momentum(&self) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (axis, value) in out.iter_mut().enumerate() {
            let mut total = crate::sum::Kahan::new();
            for momentum in &self.momentum {
                total.add(momentum[axis]);
            }
            *value = total.value();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{NodeGrid, Wall, Walls};
    use physis_discir::Grid3D;

    #[test]
    fn nodes_sit_on_the_cell_corners_of_the_same_domain() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4, 8, 6).unwrap();
        let nodes = NodeGrid::new(grid.clone());
        assert_eq!(nodes.node_count(), 5 * 9 * 7);
        assert_eq!(nodes.position(0), [0.0, 0.0, 0.0]);
        let last = nodes.index(4, 8, 6);
        assert_eq!(nodes.position(last), [1.0, 2.0, 3.0]);
        let (i, j, k) = nodes.coords(nodes.index(3, 5, 2));
        assert_eq!((i, j, k), (3, 5, 2));
        assert_eq!(nodes.position(nodes.index(1, 1, 1)), [0.25, 0.25, 0.5]);
    }

    #[test]
    fn free_slip_zeroes_only_the_normal_component() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2, 2, 2).unwrap();
        let mut nodes = NodeGrid::new(grid);
        for node in 0..nodes.node_count() {
            *nodes.velocity_mut(node) = [1.0, 2.0, 3.0];
        }
        nodes.apply_walls(&Walls::floor_free_slip());
        for k in 0..nodes.nz() {
            for j in 0..nodes.ny() {
                for i in 0..nodes.nx() {
                    let velocity = nodes.velocity(nodes.index(i, j, k));
                    if k == 0 {
                        assert_eq!(velocity, [1.0, 2.0, 0.0]);
                    } else {
                        assert_eq!(velocity, [1.0, 2.0, 3.0]);
                    }
                }
            }
        }
        assert_eq!(Walls::floor_free_slip().at(2, false), Wall::FreeSlip);
    }
}
