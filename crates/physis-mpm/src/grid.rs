//! The background grid: `physis_discir::Grid3D` cells, MPM nodes at the corners.
//!
//! `Grid3D` is cell-centred and owns the domain `[x0, x1] × [y0, y1] × [z0, z1]`
//! with one ghost ring. MPM nodes are the cell corners of the same lattice, so a
//! grid of `nx * ny * nz` cells gives `(nx+1)(ny+1)(nz+1)` nodes at
//! `origin + (i dx, j dy, k dz)`. That keeps one convention for the domain: the
//! walls are the six faces of the same cuboid the finite-volume solver uses.
//!
//! The lattice carries [`GHOST`] extra node layer outside every face. The
//! quadratic kernel reaches 1.5 cells, so a particle in the outer half cell
//! needs a node beyond the face; merging that node into the face node would
//! halve the velocity gradient there. At an open face the ghost nodes are
//! ordinary free nodes. At a wall they are the mirror image of the first
//! interior layer (see [`NodeGrid::apply_walls`]).
//!
//! [`NodeGrid`] holds the per-node transfer arrays. Mass is accumulated exactly
//! (see [`crate::sum`]) and finalised to `f64`; momentum and force are plain
//! sums, and their drift is reported rather than assumed.

use physis_discir::Grid3D;

/// Node layers outside each face of the domain.
pub const GHOST: usize = 1;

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
    /// An empty node lattice matching `geometry`, plus its ghost layer.
    pub fn new(geometry: Grid3D) -> Self {
        let nodes = [geometry.nx(), geometry.ny(), geometry.nz()]
            .into_iter()
            .try_fold(1_usize, |total, cells| {
                total.checked_mul(cells.checked_add(1 + 2 * GHOST)?)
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

    /// Nodes along `x`: one more than cells, plus the ghost layers.
    pub fn nx(&self) -> usize {
        self.geometry.nx() + 1 + 2 * GHOST
    }

    /// Nodes along `y`.
    pub fn ny(&self) -> usize {
        self.geometry.ny() + 1 + 2 * GHOST
    }

    /// Nodes along `z`.
    pub fn nz(&self) -> usize {
        self.geometry.nz() + 1 + 2 * GHOST
    }

    /// Total number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Flat node index. Indices count the ghost layer, so the node on the low
    /// corner of the domain is `(GHOST, GHOST, GHOST)`.
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx() * (j + self.ny() * k)
    }

    /// Position of node `(i, j, k)`.
    pub fn node_position(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let origin = self.geometry.origin();
        [
            origin[0] + (i as f64 - GHOST as f64) * self.geometry.dx(),
            origin[1] + (j as f64 - GHOST as f64) * self.geometry.dy(),
            origin[2] + (k as f64 - GHOST as f64) * self.geometry.dz(),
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

    /// Applies the walls after the grid update.
    ///
    /// A wall makes the velocity field its own mirror image: odd across the
    /// face in the normal component, and also in the tangential ones for a
    /// no-slip wall. The face node then has zero velocity in the odd
    /// components, and a ghost node and its interior partner move together
    /// with the momentum that the particles gave to both.
    pub fn apply_walls(&mut self, walls: &Walls) {
        if *walls == Walls::open() {
            return;
        }
        let counts = [self.nx(), self.ny(), self.nz()];
        let strides = [1, counts[0], counts[0] * counts[1]];
        // Mass that moves with each node. A pair shares its total, so the
        // three axes can be folded one after the other at edges and corners.
        let mut moving = self.mass.clone();
        for axis in 0..3 {
            for high in [false, true] {
                let wall = walls.at(axis, high);
                if wall == Wall::Open {
                    continue;
                }
                let mirror = |mut velocity: [f64; 3]| {
                    match wall {
                        Wall::NoSlip => velocity = velocity.map(|value| -value),
                        _ => velocity[axis] = -velocity[axis],
                    }
                    velocity
                };
                let face = if high {
                    counts[axis] - 1 - GHOST
                } else {
                    GHOST
                };
                for base in (0..self.nodes)
                    .filter(|node| (node / strides[axis]).is_multiple_of(counts[axis]))
                {
                    let at = |layer: usize| base + layer * strides[axis];
                    for depth in 1..=GHOST {
                        let (ghost, inner) = if high {
                            (at(face + depth), at(face - depth))
                        } else {
                            (at(face - depth), at(face + depth))
                        };
                        let total = moving[ghost] + moving[inner];
                        if total > 0.0 {
                            let reflected = mirror(self.velocity[ghost]);
                            for (value, image) in self.velocity[inner].iter_mut().zip(reflected) {
                                *value = (moving[inner] * *value + moving[ghost] * image) / total;
                            }
                            moving[ghost] = total;
                            moving[inner] = total;
                        }
                        self.velocity[ghost] = mirror(self.velocity[inner]);
                    }
                    let velocity = &mut self.velocity[at(face)];
                    match wall {
                        Wall::NoSlip => *velocity = [0.0; 3],
                        _ => velocity[axis] = 0.0,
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
    use super::{GHOST, NodeGrid, Wall, Walls};
    use physis_discir::Grid3D;

    #[test]
    fn nodes_sit_on_the_cell_corners_of_the_same_domain() {
        let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4, 8, 6).unwrap();
        let nodes = NodeGrid::new(grid.clone());
        assert_eq!(nodes.node_count(), 7 * 11 * 9);
        assert_eq!(
            nodes.position(nodes.index(GHOST, GHOST, GHOST)),
            [0.0, 0.0, 0.0]
        );
        let last = nodes.index(4 + GHOST, 8 + GHOST, 6 + GHOST);
        assert_eq!(nodes.position(last), [1.0, 2.0, 3.0]);
        let (i, j, k) = nodes.coords(nodes.index(3, 5, 2));
        assert_eq!((i, j, k), (3, 5, 2));
        assert_eq!(nodes.position(nodes.index(2, 2, 2)), [0.25, 0.25, 0.5]);
        assert_eq!(nodes.position(0), [-0.25, -0.25, -0.5]);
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
                    if k == GHOST {
                        assert_eq!(velocity, [1.0, 2.0, 0.0]);
                    } else if k < GHOST {
                        assert_eq!(velocity, [1.0, 2.0, -3.0]);
                    } else {
                        assert_eq!(velocity, [1.0, 2.0, 3.0]);
                    }
                }
            }
        }
        assert_eq!(Walls::floor_free_slip().at(2, false), Wall::FreeSlip);
    }

    /// Folding a ghost layer onto its partner must keep the momentum of the
    /// components the wall leaves alone, including at edges and corners.
    #[test]
    fn walls_keep_tangential_momentum_and_mirror_the_ghosts() {
        let mut nodes = NodeGrid::new(Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 5, 4, 6).unwrap());
        for node in 0..nodes.node_count() {
            nodes.set_mass(node, 1.0 + (node % 7) as f64);
            *nodes.velocity_mut(node) = [1.5, 0.1 * (node % 5) as f64, -0.7];
        }
        let walls = Walls {
            left: Wall::FreeSlip,
            bottom: Wall::FreeSlip,
            top: Wall::NoSlip,
            ..Walls::open()
        };
        let momentum = |nodes: &NodeGrid, keep: &dyn Fn(usize) -> bool| -> f64 {
            (0..nodes.node_count())
                .filter(|node| keep(nodes.coords(*node).1))
                .map(|node| nodes.mass(node) * nodes.velocity(node)[2])
                .sum()
        };
        // The no-slip side takes all momentum, so count the other half.
        let lower = |j: usize| j < 4;
        let before = momentum(&nodes, &lower);
        nodes.apply_walls(&walls);
        assert!((momentum(&nodes, &lower) - before).abs() < 1e-12 * before.abs());
        for k in 0..nodes.nz() {
            for j in 0..nodes.ny() {
                let ghost = nodes.velocity(nodes.index(0, j, k));
                let inner = nodes.velocity(nodes.index(2, j, k));
                assert_eq!(ghost, [-inner[0], inner[1], inner[2]]);
                assert_eq!(nodes.velocity(nodes.index(1, j, k))[0], 0.0);
            }
            for i in 0..nodes.nx() {
                let ghost = nodes.velocity(nodes.index(i, 0, k));
                let inner = nodes.velocity(nodes.index(i, 2, k));
                assert_eq!(ghost, [inner[0], -inner[1], inner[2]]);
                let top = nodes.velocity(nodes.index(i, 6, k));
                assert_eq!(top, nodes.velocity(nodes.index(i, 4, k)).map(|v| -v));
                assert_eq!(nodes.velocity(nodes.index(i, 5, k)), [0.0; 3]);
            }
        }
    }
}
