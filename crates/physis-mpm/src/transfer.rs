//! Quadratic B-spline transfer between particles and grid nodes.
//!
//! The kernel is a separable quadratic B-spline with support `±1.5 dx`: a
//! particle touches at most 27 nodes (3 per axis). Its value and slope on one
//! axis, with `f` the fractional cell coordinate of the particle and nodes at
//! integer offsets, are
//!
//! ```text
//! |f| ≤ ½ :  w₋₁ = ½(½ - f)²   w₀ = ¾ - f²   w₊₁ = ½(½ + f)²
//! |f| > ½ :  w₋₁ = ½(½ + g)²   w₀ = ¾ - g²   w₊₁ = ½(½ - g)²,  g = f - 1
//! ```
//!
//! with the two neighbours on the far side of the particle (the third weight is
//! forced to `1 - w₀ - w₁` so the three add to one bit-exactly, and its
//! derivative to `-(d₀ + d₁)` so the gradients add to zero). The product of the
//! three axes gives the 27 weights; `Σ w = 1` and `Σ ∇w = 0` hold by
//! construction.
//!
//! The mass scatter is exact: every particle's mass is split into 27 rounded
//! shares, and the rounding residual `m - Σ shares` — computed in an exact
//! expansion — is added to the particle's heaviest node. The transfer ledger
//! therefore reports the same bit pattern for the particle total and the
//! transferred total, and [`scatter`] returns both so a caller can assert it.

use crate::grid::{GHOST, NodeGrid};
use crate::mat3::Mat3;
use crate::material::NeoHookean;
use crate::particle::Particle;
use crate::sum::ExactSum;

/// Maximum number of nodes one particle touches with a quadratic B-spline.
pub const STENCIL: usize = 27;

/// Which sub-grid term the gather keeps, i.e. how much transfer damping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransferScheme {
    /// Affine particle-in-cell: the particle carries `C = ∂v/∂x`, and the
    /// scatter returns the affine part of its velocity field to the grid.
    /// Nearly dissipation-free for resolved motion.
    #[default]
    Apic,
    /// Particle-in-cell: the particle keeps only `v`, so sub-grid motion is
    /// averaged away every step and the body loses energy to numerical damping.
    Pic,
}

impl TransferScheme {
    /// Whether the scheme uses the APIC affine matrix.
    pub fn uses_affine(self) -> bool {
        matches!(self, TransferScheme::Apic)
    }
}

/// One particle's interpolation stencil.
#[derive(Clone, Copy, Debug)]
pub struct Stencil {
    /// Flat node indices, already clamped to the node lattice and its ghosts.
    pub nodes: [usize; STENCIL],
    /// Kernel weights, summing to one.
    pub weights: [f64; STENCIL],
    /// Kernel gradients with respect to the physical coordinate (1/m).
    pub gradients: [[f64; 3]; STENCIL],
}

/// Builds the stencil for a point.
///
/// The ghost layer gives every point in the domain, and up to half a cell
/// outside it, its full support, so a linear velocity field has its exact
/// value and gradient there. Farther out, nodes are clamped to the ghost
/// layer: that conserves mass but loses the gradient, so a body must stay in
/// the domain.
pub fn stencil(grid: &NodeGrid, position: [f64; 3]) -> Stencil {
    centred_stencil(grid, position).0
}

// APIC must measure the affine part about the weighted node centroid in
// both directions. Clamping merges neighbours, shifting that centroid away
// from the particle, but preserves separability and diagonal covariance.
fn centred_stencil(grid: &NodeGrid, position: [f64; 3]) -> (Stencil, [[f64; 3]; 3]) {
    let mut offsets = [[0.; 3]; 3];
    let geometry = grid.geometry();
    let origin = geometry.origin();
    let steps = [geometry.dx(), geometry.dy(), geometry.dz()];
    let cells = [geometry.nx(), geometry.ny(), geometry.nz()];
    let mut axis = [[0_usize; 3]; 3];
    let mut weights = [[0.0_f64; 3]; 3];
    let mut slopes = [[0.0_f64; 3]; 3];
    for direction in 0..3 {
        let (indices, w, d) = axis_weights(
            origin[direction],
            steps[direction],
            cells[direction],
            position[direction],
        );
        // Work in cells relative to the middle node. Subtracting absolute
        // world coordinates loses the fractional centroid on a distant grid.
        let [lo, mid, hi] = indices;
        let low = -((mid - lo) as f64);
        let high = (hi - mid) as f64;
        let mean = low * w[0] + high * w[2];
        offsets[direction] = [low, 0., high].map(|x| (x - mean) * steps[direction]);
        axis[direction] = indices;
        weights[direction] = w;
        slopes[direction] = d;
    }
    let mut out = Stencil {
        nodes: [0; STENCIL],
        weights: [0.0; STENCIL],
        gradients: [[0.0; 3]; STENCIL],
    };
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let slot = (a * 3 + b) * 3 + c;
                out.nodes[slot] = grid.index(axis[0][a], axis[1][b], axis[2][c]);
                out.weights[slot] = weights[0][a] * weights[1][b] * weights[2][c];
                out.gradients[slot] = [
                    slopes[0][a] * weights[1][b] * weights[2][c],
                    weights[0][a] * slopes[1][b] * weights[2][c],
                    weights[0][a] * weights[1][b] * slopes[2][c],
                ];
            }
        }
    }
    (out, offsets)
}

// Invert the (a * 3 + b) * 3 + c ordering used to pack the stencil.
fn slot_offset(offsets: &[[f64; 3]; 3], slot: usize) -> [f64; 3] {
    [
        offsets[0][slot / 9],
        offsets[1][slot / 3 % 3],
        offsets[2][slot % 3],
    ]
}

impl Stencil {
    /// The node carrying the largest share of this particle.
    pub fn heaviest(&self) -> usize {
        let mut best = 0;
        for slot in 1..STENCIL {
            if self.weights[slot] > self.weights[best] {
                best = slot;
            }
        }
        best
    }
}

/// One-dimensional quadratic B-spline nodes, weights and slopes.
fn axis_weights(
    origin: f64,
    step: f64,
    cells: usize,
    coordinate: f64,
) -> ([usize; 3], [f64; 3], [f64; 3]) {
    let last = (cells + 2 * GHOST) as isize;
    let scaled = (coordinate - origin) / step;
    let base = scaled.floor();
    let fraction = scaled - base;
    let base = base as isize + GHOST as isize;
    let clamp = |index: isize| index.clamp(0, last) as usize;
    if fraction < 0.5 {
        let w0 = 0.5 * (0.5 - fraction) * (0.5 - fraction);
        let w1 = 0.75 - fraction * fraction;
        let w2 = 1.0 - w0 - w1;
        let d0 = -(0.5 - fraction);
        let d1 = -2.0 * fraction;
        let d2 = -(d0 + d1);
        (
            [clamp(base - 1), clamp(base), clamp(base + 1)],
            [w0, w1, w2],
            [d0 / step, d1 / step, d2 / step],
        )
    } else {
        let shifted = fraction - 1.0;
        let w0 = 0.5 * (0.5 - shifted) * (0.5 - shifted);
        let w1 = 0.75 - shifted * shifted;
        // Not `1 - w0 - w1`: just past the half-cell point that subtraction
        // cancels to zero or noise while the slope stays finite, which puts a
        // force on a node that has no mass.
        let w2 = 0.5 * (0.5 + shifted) * (0.5 + shifted);
        let d0 = -(0.5 - shifted);
        let d1 = -2.0 * shifted;
        let d2 = 0.5 + shifted;
        (
            [clamp(base), clamp(base + 1), clamp(base + 2)],
            [w0, w1, w2],
            [d0 / step, d1 / step, d2 / step],
        )
    }
}

/// What a scatter moved, with the mass totals that must agree exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterAudit {
    /// Exact total mass of the particles, rounded once.
    pub particle_mass: f64,
    /// Exact total mass written to the grid nodes, rounded once.
    pub transferred_mass: f64,
    /// Compensated sum of the finalised node masses (shows the last-bit gap
    /// between the exact total and the stored `f64` nodes).
    pub node_mass_total: f64,
    /// Particle momentum `Σ m v` before the scatter, compensated.
    pub particle_momentum: [f64; 3],
}

impl ScatterAudit {
    /// Whether the transfer moved exactly the mass the particles held.
    pub fn mass_is_exact(&self) -> bool {
        self.particle_mass == self.transferred_mass
    }

    /// Relative gap between the stored node masses and the particle mass.
    pub fn node_mass_gap(&self) -> f64 {
        (self.node_mass_total - self.particle_mass).abs() / self.particle_mass
    }
}

/// Particle-to-grid scatter: node mass, momentum and internal force.
///
/// The internal force uses the Kirchhoff stress,
/// `f_i = -Σ_p V_p⁰ τ_p ∇w_ip`, which is the standard weak-form force with the
/// reference volume. Returns `None` if a particle's deformation gradient is not
/// invertible.
pub fn scatter(
    particles: &[Particle],
    grid: &mut NodeGrid,
    material: &NeoHookean,
    scheme: TransferScheme,
) -> Option<ScatterAudit> {
    grid.clear();
    let mut particle_mass = ExactSum::new();
    let mut transferred_mass = ExactSum::new();
    let mut particle_momentum = [crate::sum::Kahan::new(); 3];
    let mut shares = [0.0_f64; STENCIL];
    let mut residual = ExactSum::new();

    for particle in particles {
        particle_mass.add(particle.mass);
        for (axis, total) in particle_momentum.iter_mut().enumerate() {
            total.add(particle.mass * particle.velocity[axis]);
        }
        let (stencil, offsets) = centred_stencil(grid, particle.position);
        residual.reset();
        for (share, weight) in shares.iter_mut().zip(stencil.weights.iter()) {
            *share = particle.mass * weight;
            residual.add(-*share);
        }
        // The exact rounding residual of the split goes back to the particle's
        // heaviest node, so `Σ_nodes mass == Σ_particles mass` bit for bit.
        residual.add(particle.mass);
        let heaviest_node = stencil.nodes[stencil.heaviest()];
        for part in residual.parts() {
            transferred_mass.add(*part);
            grid.add_mass(heaviest_node, *part);
        }

        let stress = material.kirchhoff_stress(&particle.deformation)?;
        for (slot, share) in shares.iter().enumerate() {
            let node = stencil.nodes[slot];
            let share = *share;
            transferred_mass.add(share);
            grid.add_mass(node, share);

            let mut velocity = particle.velocity;
            if scheme.uses_affine() {
                let affine = particle.affine.mul_vec(slot_offset(&offsets, slot));
                for (component, increment) in velocity.iter_mut().zip(affine) {
                    *component += increment;
                }
            }
            let momentum = grid.momentum_mut(node);
            for (component, speed) in momentum.iter_mut().zip(velocity) {
                *component += share * speed;
            }
            let gradient = stencil.gradients[slot];
            let traction = stress.mul_vec(gradient);
            let force = grid.force_mut(node);
            for (component, component_traction) in force.iter_mut().zip(traction) {
                *component -= particle.rest_volume * component_traction;
            }
        }
    }

    let mut node_total = crate::sum::Kahan::new();
    node_total.extend(grid.finish_mass().iter().copied());
    Some(ScatterAudit {
        particle_mass: particle_mass.value(),
        transferred_mass: transferred_mass.value(),
        node_mass_total: node_total.value(),
        particle_momentum: [
            particle_momentum[0].value(),
            particle_momentum[1].value(),
            particle_momentum[2].value(),
        ],
    })
}

/// Grid-to-particle gather, followed by advection of position and `F`.
///
/// For a particle at `x_p` the stencil nodes are `x_i`, so
///
/// ```text
/// v_p    = Σ w_ip v_i
/// ∇v_p   = Σ v_i ⊗ ∇w_ip
/// r_i    = x_i - Σ w_jp x_j
/// C_p    = Σ w_ip v_i r_iᵀ · diag(Σ w_ip r_i²)⁻¹     (APIC)
/// x_p   += dt v_p
/// F_p   += dt ∇v_p F_p
/// ```
///
/// The gather uses the same weights as the scatter, so the pair is the adjoint
/// of one smoothing operator; APIC adds the affine term that stops it from
/// averaging away sub-grid velocity.
///
/// The last line is the standard first-order update of the deformation
/// gradient, exact for a spatially constant velocity gradient over the step.
pub fn gather(
    particles: &mut [Particle],
    grid: &NodeGrid,
    dt: f64,
    scheme: TransferScheme,
) -> Option<()> {
    for particle in particles.iter_mut() {
        let (stencil, offsets) = centred_stencil(grid, particle.position);
        let mut velocity = [0.0; 3];
        let mut gradient = Mat3::ZERO;
        let mut affine_numerator = Mat3::ZERO;
        let mut moment = [0.0; 3];
        for slot in 0..STENCIL {
            let weight = stencil.weights[slot];
            let node_velocity = grid.velocity(stencil.nodes[slot]);
            for (component, speed) in velocity.iter_mut().zip(node_velocity) {
                *component += weight * speed;
            }
            let kernel_gradient = stencil.gradients[slot];
            gradient = gradient + Mat3::outer(node_velocity, kernel_gradient);
            if !scheme.uses_affine() {
                continue;
            }
            let offset = slot_offset(&offsets, slot);
            affine_numerator = affine_numerator + Mat3::outer(node_velocity, offset).scale(weight);
            for (value, distance) in moment.iter_mut().zip(offset) {
                *value += weight * distance * distance;
            }
        }
        particle.velocity = velocity;
        if scheme.uses_affine() {
            // The moment matrix is diagonal by separability of the kernel, so
            // the least-squares fit normalises column by column.
            let mut affine = Mat3::ZERO;
            for (row, numerator_row) in affine_numerator.rows.iter().enumerate() {
                for (column, value) in affine.rows[row].iter_mut().enumerate() {
                    *value = if moment[column] > 0.0 {
                        numerator_row[column] / moment[column]
                    } else {
                        0.0
                    };
                }
            }
            particle.affine = affine;
        } else {
            particle.affine = Mat3::ZERO;
        }
        let deformation = Mat3::identity_plus(dt, &gradient) * particle.deformation;
        let jacobian = deformation.determinant();
        if !jacobian.is_finite() || jacobian <= 0.0 {
            return None;
        }
        particle.deformation = deformation;
        for (component, speed) in particle.position.iter_mut().zip(velocity) {
            *component += dt * speed;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::{STENCIL, TransferScheme, gather, scatter, stencil};
    use crate::grid::NodeGrid;
    use crate::material::NeoHookean;
    use crate::particle::Particle;
    use physis_discir::Grid3D;

    fn grid() -> NodeGrid {
        NodeGrid::new(Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 8, 8, 8).unwrap())
    }

    /// Up to and just past a face, a linear velocity field must give its exact
    /// value and gradient. Without the ghost layer the gradient at the face is
    /// half of it.
    #[test]
    fn a_linear_field_has_its_exact_gradient_up_to_the_faces() {
        let mut nodes = grid();
        let slope = [[0.7, -0.2, 0.4], [0.1, 0.3, -0.6], [-0.5, 0.2, 0.9]];
        let field =
            |x: [f64; 3]| slope.map(|row| 0.25 + (0..3).map(|a| row[a] * x[a]).sum::<f64>());
        for node in 0..nodes.node_count() {
            let velocity = field(nodes.position(node));
            *nodes.velocity_mut(node) = velocity;
        }
        let dx = 0.125;
        for near in [-0.49, -0.25, 0.0, 0.1, 0.25, 0.4, 0.5, 1.3] {
            for position in [
                [near * dx, 0.4, 1.0 - near * dx],
                [1.0 - near * dx, near * dx, 0.5],
            ] {
                let stencil = stencil(&nodes, position);
                let expected = field(position);
                for component in 0..3 {
                    let mut value = 0.0;
                    let mut gradient = [0.0; 3];
                    for slot in 0..STENCIL {
                        let speed = nodes.velocity(stencil.nodes[slot])[component];
                        value += stencil.weights[slot] * speed;
                        for (sum, part) in gradient.iter_mut().zip(stencil.gradients[slot]) {
                            *sum += part * speed;
                        }
                    }
                    assert!((value - expected[component]).abs() < 1e-12);
                    for (got, want) in gradient.iter().zip(slope[component]) {
                        assert!((got - want).abs() < 1e-11, "{near}: {got} vs {want}");
                    }
                }
            }
        }
    }

    /// An outer node's slope must never outrun its weight: force goes with the
    /// slope and mass with the weight, and `slope² = 2·weight` for both.
    #[test]
    fn outer_weights_keep_their_slopes_next_to_the_half_cell() {
        for offset in [1e-12, 1e-9, 5e-9, 1e-6, 1e-3, 0.25] {
            for fraction in [0.5 - offset, 0.5 + offset] {
                let (_, weights, slopes) = super::axis_weights(0.0, 1.0, 8, 3.0 + fraction);
                for side in [0, 2] {
                    let expected = 0.5 * slopes[side] * slopes[side];
                    assert!(
                        (weights[side] - expected).abs() <= 1e-9 * expected,
                        "fraction {fraction}: weight {} slope {}",
                        weights[side],
                        slopes[side]
                    );
                }
            }
        }
    }

    /// Invariant over every coordinate: weights are non-negative and sum to
    /// one, slopes sum to zero, and a node with no weight has no slope.
    /// Swept over varied grids, densely around the half-cell point where the
    /// stencil changes over.
    #[test]
    fn spline_weights_stay_a_partition_of_unity_with_no_massless_slope() {
        let mut state = 1_u64;
        let mut random = move || {
            // Splitmix64, so that the sweep is varied and repeatable.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64
        };
        let check = |origin: f64, step: f64, coordinate: f64| {
            let (_, weights, slopes) = super::axis_weights(origin, step, 16, coordinate);
            let case = format!("origin {origin}, step {step}, coordinate {coordinate:?}");
            assert!(weights.iter().all(|&w| w >= 0.0), "{case}: {weights:?}");
            assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{case}");
            assert!((slopes.iter().sum::<f64>() * step).abs() <= 1e-12, "{case}");
            for (weight, slope) in weights.into_iter().zip(slopes) {
                assert!(weight > 0.0 || slope == 0.0, "{case}: slope {slope}");
            }
        };
        for trial in 0..64 {
            // The first grid is exact in binary, so a half is a half.
            let (origin, step) = if trial == 0 {
                (0.0, 1.0)
            } else {
                (4.0 * random() - 2.0, 10f64.powf(3.0 * random() - 3.0))
            };
            for cell in 1..15 {
                let half = origin + step * (f64::from(cell) + 0.5);
                let (mut below, mut above) = (half, half);
                for _ in 0..16 {
                    check(origin, step, below);
                    check(origin, step, above);
                    below = below.next_down();
                    above = above.next_up();
                }
                for power in 2..=52 {
                    let offset = step * 0.5f64.powi(power);
                    check(origin, step, half - offset);
                    check(origin, step, half + offset);
                }
                check(origin, step, origin + step * (f64::from(cell) + random()));
            }
        }
    }

    #[test]
    fn clamped_apic_transfers_preserve_translation_and_affine_momentum() {
        use crate::{Mpm, MpmConfig};
        let material = NeoHookean::from_youngs(2e5, 0.3, 1000.).unwrap();
        for x in [0.0, 0.01, 0.25, 0.99, 1.0] {
            let mut nodes = grid();
            let mut particle = Particle::at_rest([x, 0.5, 1.0 - x], 1., 0.001);
            particle.velocity = [0., 1., 0.];
            let mut body = Mpm::new(
                nodes.geometry().clone(),
                material,
                vec![particle],
                MpmConfig::new(0.0001),
            );
            for _ in 0..3 {
                let audit = body.step().unwrap();
                assert!(audit.transfer_momentum_drift < 1e-13, "{audit:?}");
                assert!((body.particles()[0].velocity[1] - 1.).abs() < 1e-13);
                assert!(
                    body.particles()[0].affine.rows[1]
                        .iter()
                        .all(|v| v.abs() < 1e-12)
                );
            }
            particle.affine.rows[1] = [3., 0., -2.];
            let audit = scatter(&[particle], &mut nodes, &material, TransferScheme::Apic).unwrap();
            let momentum: f64 = (0..nodes.node_count()).map(|i| nodes.momentum(i)[1]).sum();
            assert!((momentum - audit.particle_momentum[1]).abs() < 1e-14);
        }
    }

    #[test]
    fn apic_is_centred_at_translated_faces_and_corners() {
        let origin = 1.0e9;
        let geometry = Grid3D::new(
            origin,
            -origin,
            origin,
            origin + 1.,
            -origin + 1.,
            origin + 1.,
            8,
            8,
            8,
        )
        .unwrap();
        let mut nodes = NodeGrid::new(geometry);
        let material = NeoHookean::from_youngs(2e5, 0.3, 1000.).unwrap();
        let translation = [0.75, 1., -0.25];
        for position in [
            [0.01, 0.5, 0.5],
            [0.5, 0.01, 0.5],
            [0.5, 0.99, 0.5],
            [0.5, 0.5, 0.99],
            [0., 0., 0.],
            [1., 1., 1.],
            [0.01, 0.99, 0.02],
        ] {
            let world = std::array::from_fn(|d| nodes.geometry().origin()[d] + position[d]);
            let mut particle = Particle::at_rest(world, 0.7, 0.0007);
            for node in 0..nodes.node_count() {
                *nodes.velocity_mut(node) = translation;
            }
            gather(
                std::slice::from_mut(&mut particle),
                &nodes,
                0.,
                TransferScheme::Apic,
            )
            .unwrap();
            for (axis, expected) in translation.iter().enumerate() {
                assert!((particle.velocity[axis] - expected).abs() < 1e-14);
                assert!(
                    particle.affine.rows[axis].iter().all(|v| v.abs() < 1e-12),
                    "at {position:?}: {:?}",
                    particle.affine
                );
            }

            particle.affine.rows = [[1., 2., 3.], [4., 0., -1.], [-1., 0.5, -2.]];
            let audit = scatter(&[particle], &mut nodes, &material, TransferScheme::Apic).unwrap();
            assert_eq!(
                audit.particle_mass.to_bits(),
                audit.transferred_mass.to_bits()
            );
            for axis in 0..3 {
                let momentum: f64 = (0..nodes.node_count())
                    .map(|node| nodes.momentum(node)[axis])
                    .sum();
                assert!(
                    (momentum - audit.particle_momentum[axis]).abs() < 1e-14,
                    "at {position:?}, axis {axis}"
                );
            }
        }
    }

    #[test]
    fn weights_and_gradients_form_a_partition() {
        let nodes = grid();
        for &offset in &[0.0, 0.13, 0.5, 0.51, 0.87, 0.99] {
            let point = [0.25 + offset * 0.125, 0.4, 0.6];
            let s = stencil(&nodes, point);
            let weight_sum: f64 = s.weights.iter().sum();
            assert!((weight_sum - 1.0).abs() < 1e-15, "Σw = {weight_sum}");
            for axis in 0..3 {
                let gradient_sum: f64 = s.gradients.iter().map(|d| d[axis]).sum();
                let scale = 1.0 / nodes.geometry().dx();
                assert!(gradient_sum.abs() < 1e-9 * scale, "Σ∇w = {gradient_sum}");
            }
        }
    }

    #[test]
    fn stencil_reproduces_a_linear_field() {
        let nodes = grid();
        let point = [0.31, 0.52, 0.77];
        let s = stencil(&nodes, point);
        let mut moment = [0.0; 3];
        for slot in 0..STENCIL {
            let position = nodes.position(s.nodes[slot]);
            for axis in 0..3 {
                moment[axis] += s.weights[slot] * (position[axis] - point[axis]);
            }
            assert!(s.weights[slot] <= 1.0);
        }
        for (axis, value) in moment.iter().enumerate() {
            assert!(value.abs() < 1e-15, "axis {axis} first moment {value}");
        }
    }

    #[test]
    fn scatter_conserves_mass_bit_for_bit_with_random_particles() {
        let mut nodes = grid();
        let material = NeoHookean::new(1.0e5, 5.0e4, 1000.0).unwrap();
        let mut particles = Vec::new();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for _ in 0..1000 {
            let position = [0.2 + 0.6 * next(), 0.2 + 0.6 * next(), 0.2 + 0.6 * next()];
            let mass = 1.0e-6 + 1.0e-4 * next();
            let mut p = Particle::at_rest(position, mass, mass / 1000.0);
            p.velocity = [next() - 0.5, next() - 0.5, next() - 0.5];
            particles.push(p);
        }
        let audit = scatter(&particles, &mut nodes, &material, TransferScheme::Apic).unwrap();
        assert!(audit.mass_is_exact(), "{audit:?}");
        assert_eq!(audit.particle_mass, audit.transferred_mass);
        assert!(
            audit.node_mass_gap() < 1e-15,
            "gap {}",
            audit.node_mass_gap()
        );
    }

    #[test]
    fn gather_returns_a_constant_velocity_between_nodes() {
        let mut nodes = grid();
        for node in 0..nodes.node_count() {
            *nodes.velocity_mut(node) = [0.3, -0.2, 0.9];
        }
        let mut particles = vec![
            Particle::at_rest([0.31, 0.52, 0.77], 1e-6, 1e-9),
            Particle::at_rest([0.5, 0.5, 0.5], 1e-6, 1e-9),
        ];
        gather(&mut particles, &nodes, 1.0e-3, TransferScheme::Apic).unwrap();
        for particle in &particles {
            for axis in 0..3 {
                let expected = [0.3, -0.2, 0.9][axis];
                assert!((particle.velocity[axis] - expected).abs() < 1e-12);
                assert!(particle.affine.rows[axis][axis].abs() < 1e-9);
            }
        }
    }

    #[test]
    fn pic_and_apic_agree_on_a_linear_velocity_field() {
        let mut nodes = grid();
        for node in 0..nodes.node_count() {
            let position = nodes.position(node);
            *nodes.velocity_mut(node) = [2.0 * position[0], -position[1], 0.5];
        }
        let mut pic = vec![Particle::at_rest([0.31, 0.52, 0.77], 1e-6, 1e-9)];
        let mut apic = pic.clone();
        gather(&mut pic, &nodes, 0.0, TransferScheme::Pic).unwrap();
        gather(&mut apic, &nodes, 0.0, TransferScheme::Apic).unwrap();
        for axis in 0..3 {
            assert!((pic[0].velocity[axis] - apic[0].velocity[axis]).abs() < 1e-12);
        }
        assert!((apic[0].affine.rows[0][0] - 2.0).abs() < 1e-9);
        assert!((apic[0].affine.rows[1][1] + 1.0).abs() < 1e-9);
    }
}
