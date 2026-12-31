//! The damage field of a cohesive crack, solved over the whole body.
//!
//! A damage that each material point computes from its own strain localises on
//! as few points as the grid allows, so the energy of a crack follows the
//! spacing instead of `G_c`. Here the damage minimises an energy that also
//! charges for its gradient, which gives a crack the width `ℓ_c`
//! ([`FractureParams::band_width`]) whatever the spacing (the phase-field
//! regularised cohesive zone model of Wu, J. Mech. Phys. Solids 103, 2017, for
//! linear softening). With the crack phase `s ∈ [0, 1]` and `x = (1 − s)²`,
//!
//! ```text
//! E(s) = ∫ g(x) ψ₀ + (G_c/ℓ_c) (1 − x) + (G_c ℓ_c/π²) |∇s|² dV
//! g(x) = x / (b + (1 − b) x),        b = ε_f/ε₀ = 2 E G_c / (f_t² ℓ_c).
//! ```
//!
//! The stiffness that is left is `g = 1 − d`. Where the strain is uniform the
//! gradient vanishes and the minimum is exactly [`FractureParams::damage`]:
//! onset at `f_t`, linear softening, and failure at `ε_f`. Where the damage
//! localises, the last two terms integrate to `G_c` per area over the profile
//! `s = 1 − sin(π|y|/ℓ_c)`, `|y| ≤ ℓ_c/2`.
//!
//! The field lives on the material points in their reference configuration, so
//! an opening crack does not stretch its own band. A point is linked to its
//! nearest neighbour along each axis, which on the lattice of
//! [`crate::particle::block`] is the usual finite-volume gradient. The minimum
//! is taken subject to `s` never decreasing, by Gauss–Seidel sweeps over the
//! points that are still moving.
//!
//! At a free end only half of the profile fits, so a crack there would cost
//! half of `G_c`. The end of a bar that a [`Grips`] holds would then always
//! break first, inside the grip. The points in a grip are therefore kept
//! intact.

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::damage::{FractureParams, Grips};
use crate::particle::Particle;

/// Damage from which a point counts as broken. The damage of a crack only tends
/// to one as it opens, because the points beside it hold it back.
pub(crate) const BROKEN: f64 = 0.999;
/// Largest change of the crack phase in the last sweep.
const TOLERANCE: f64 = 1e-8;
/// Sweeps before the solve is left as it is; the next step resumes from there.
const MAX_SWEEPS: usize = 1000;

/// Crack phase of every material point and the links between them.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CrackField {
    phase: Vec<f64>,
    /// Start of the links of each point in `links`.
    first: Vec<usize>,
    /// Neighbour and `ℓ_c²/(π² r²)`.
    links: Vec<(usize, f64)>,
    /// `b` of the module documentation, at least one.
    ratio: f64,
    /// `G_c/ℓ_c`, or the energy at onset where that is larger.
    toughness: f64,
    /// Points inside the grips.
    held: Vec<bool>,
}

impl CrackField {
    /// An intact field over the present positions of `particles`, with the
    /// grips acting along `axis`.
    pub(crate) fn new(
        params: &FractureParams,
        particles: &[Particle],
        grips: Option<Grips>,
        axis: usize,
    ) -> Self {
        let ratio = params.failure_strain() / params.onset_strain();
        let onset = 0.5 * params.tensile_strength() * params.onset_strain();
        let reach = params.band_width() / PI;
        let mut links = vec![Vec::new(); particles.len()];
        for (point, neighbour, square) in neighbours(particles) {
            let link = reach * reach / square;
            links[point].push((neighbour, link));
            links[neighbour].push((point, link));
        }
        let mut first = vec![0];
        for list in &links {
            first.push(first[first.len() - 1] + list.len());
        }
        Self {
            phase: vec![0.0; particles.len()],
            first,
            links: links.concat(),
            ratio,
            toughness: onset * ratio,
            held: particles
                .iter()
                .map(|particle| {
                    let x = particle.position[axis.min(2)];
                    grips.is_some_and(|grips| x <= grips.low_x || x >= grips.high_x)
                })
                .collect(),
        }
    }

    /// Scalar damage `d = 1 − g` of a point.
    pub(crate) fn damage(&self, point: usize) -> f64 {
        let x = (1.0 - self.phase[point]).powi(2);
        self.ratio * (1.0 - x) / (self.ratio + (1.0 - self.ratio) * x)
    }

    /// Moves the field to its minimum under the undamaged tensile energy
    /// density `energy` of every point, never lowering it.
    pub(crate) fn advance(&mut self, energy: &[f64]) {
        let floor = self.phase.clone();
        let mut active: Vec<usize> = (0..floor.len()).filter(|&i| !self.held[i]).collect();
        let mut queued = vec![false; floor.len()];
        for _ in 0..MAX_SWEEPS {
            let mut next = Vec::new();
            for &point in &active {
                queued[point] = false;
                let value = self.minimise(point, energy[point], floor[point]);
                let change = (value - self.phase[point]).abs();
                self.phase[point] = value;
                if change > TOLERANCE {
                    let links = self.first[point]..self.first[point + 1];
                    let around = self.links[links].iter().map(|link| link.0);
                    for other in around.chain([point]) {
                        if !queued[other] && !self.held[other] {
                            queued[other] = true;
                            next.push(other);
                        }
                    }
                }
            }
            if next.is_empty() {
                return;
            }
            next.sort_unstable();
            active = next;
        }
    }

    /// Minimum over one point with its neighbours held, in units of `G_c/ℓ_c`.
    fn minimise(&self, point: usize, energy: f64, floor: f64) -> f64 {
        let drive = energy / self.toughness;
        let (mut weight, mut pull) = (0.0, 0.0);
        for &(other, link) in &self.links[self.first[point]..self.first[point + 1]] {
            weight += link;
            pull += link * self.phase[other];
        }
        let b = self.ratio;
        // Half the derivative of the energy, and its own derivative.
        let slope = |s: f64| {
            let y = 1.0 - s;
            let q = b + (1.0 - b) * y * y;
            let force = drive * b / (q * q);
            (
                y * (1.0 - force) + weight * s - pull,
                force * (1.0 - 4.0 * (1.0 - b) * y * y / q) - 1.0 + weight,
            )
        };
        if slope(floor).0 >= 0.0 {
            return floor;
        }
        let (mut low, mut high) = (floor, 1.0);
        let mut s = self.phase[point].clamp(low, high);
        for _ in 0..60 {
            let (value, rate) = slope(s);
            if value < 0.0 {
                low = s;
            } else {
                high = s;
            }
            let newton = s - value / rate;
            let next = if newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            let step = (next - s).abs();
            s = next;
            if step < 0.01 * TOLERANCE {
                break;
            }
        }
        s
    }
}

/// Pairs `(point, neighbour, squared distance)` of points that are next to each
/// other along one axis, each once.
fn neighbours(particles: &[Particle]) -> Vec<(usize, usize, f64)> {
    let size = particles
        .iter()
        .map(|particle| particle.rest_volume.cbrt())
        .fold(0.0, f64::max);
    let bin = |position: [f64; 3]| position.map(|x| (x / size).floor() as i64);
    let mut bins: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (index, particle) in particles.iter().enumerate() {
        bins.entry(bin(particle.position)).or_default().push(index);
    }
    let mut pairs = Vec::new();
    for (index, particle) in particles.iter().enumerate() {
        let home = bin(particle.position);
        let mut nearest = [None::<(usize, f64)>; 3];
        for offset in 0..125 {
            let key = [
                home[0] + offset % 5 - 2,
                home[1] + offset / 5 % 5 - 2,
                home[2] + offset / 25 - 2,
            ];
            for &other in bins.get(&key).into_iter().flatten() {
                let r: [f64; 3] = std::array::from_fn(|axis| {
                    particles[other].position[axis] - particle.position[axis]
                });
                let square: f64 = r.iter().map(|x| x * x).sum();
                for axis in 0..3 {
                    // Within 45° of the axis and less than two spacings away.
                    if r[axis] > 0.0
                        && 2.0 * r[axis] * r[axis] > square * (1.0 + 1e-9)
                        && square < 3.0 * size * size
                        && nearest[axis].is_none_or(|(_, best)| square < best)
                    {
                        nearest[axis] = Some((other, square));
                    }
                }
            }
        }
        pairs.extend(
            nearest
                .into_iter()
                .flatten()
                .map(|(other, square)| (index, other, square)),
        );
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::{CrackField, neighbours};
    use crate::damage::FractureParams;
    use crate::particle::{Particle, block};

    const YOUNGS: f64 = 1.0e4;

    /// `ε_f = 8 ε₀`, with a band of ten spacings.
    fn params(dx: f64) -> FractureParams {
        FractureParams::new(200.0, 160.0 * dx, 10.0 * dx, YOUNGS).unwrap()
    }

    fn energy(strain: f64) -> f64 {
        0.5 * YOUNGS * strain * strain
    }

    fn row(count: usize) -> Vec<Particle> {
        block([0.0; 3], [count as f64 * 0.01, 0.01, 0.01], 0.01, 1.0).unwrap()
    }

    #[test]
    fn a_lattice_links_each_point_to_its_face_neighbours() {
        // Spacings of 0.1, 0.125 and 0.15 m.
        let bar = block([0.0; 3], [0.5, 0.5, 0.45], 0.13, 1.0).unwrap();
        let counts = [4, 4, 3];
        assert_eq!(bar.len(), 48);
        let pairs = neighbours(&bar);
        assert_eq!(pairs.len(), 3 * 4 * 3 + 4 * 3 * 3 + 4 * 4 * 2);
        for (point, other, square) in pairs {
            let steps = [0.5 / 4.0, 0.5 / 4.0, 0.45 / 3.0];
            let moved = (0..3).filter(|&axis| {
                (bar[point].position[axis] - bar[other].position[axis]).abs() > 1e-9
            });
            let axes: Vec<_> = moved.collect();
            assert_eq!(axes.len(), 1, "{counts:?}");
            assert!((square - steps[axes[0]] * steps[axes[0]]).abs() < 1e-12);
        }
    }

    #[test]
    fn a_uniform_strain_follows_the_local_softening_law() {
        let params = params(0.01);
        let mut field = CrackField::new(&params, &row(20), None, 0);
        for step in 1..=100 {
            let strain = 0.01 * step as f64 * params.failure_strain();
            field.advance(&[energy(strain); 20]);
            for point in 0..20 {
                let error = field.damage(point) - params.damage(strain);
                assert!(error.abs() < 1e-3, "{strain}: {error:e}");
            }
        }
    }

    #[test]
    fn a_localised_crack_costs_the_fracture_energy() {
        // Only one layer is strained, so the gradient alone sets the width.
        let params = params(0.01);
        for count in [41, 81] {
            let mut field = CrackField::new(&params, &row(count), None, 0);
            let mut load = vec![0.0; count];
            load[count / 2] = 1e4 * energy(params.failure_strain());
            field.advance(&load);
            let mut cost = 0.0;
            let mut width = 0;
            for (point, s) in field.phase.iter().enumerate() {
                cost += 1.0 - (1.0 - s).powi(2);
                width += usize::from(*s > 1e-6);
                for &(other, link) in &field.links[field.first[point]..field.first[point + 1]] {
                    cost += 0.5 * link * (s - field.phase[other]).powi(2);
                }
            }
            // `cost` is in units of G_c/ℓ_c times one spacing.
            let ratio = cost / 10.0;
            assert!((ratio - 1.0).abs() < 0.02, "{ratio}");
            assert!((9..=11).contains(&width), "{width}");
        }
    }

    #[test]
    fn unloading_keeps_the_damage_and_a_grip_prevents_it() {
        let params = params(0.01);
        let grips = crate::damage::Grips {
            low_x: 0.02,
            high_x: 0.18,
            left_velocity: 0.0,
            right_velocity: 0.0,
        };
        let mut field = CrackField::new(&params, &row(20), Some(grips), 0);
        field.advance(&[energy(0.5 * params.failure_strain()); 20]);
        let loaded = field.clone();
        field.advance(&[0.0; 20]);
        assert_eq!(field, loaded);
        for point in 0..20 {
            assert_eq!(field.damage(point) > 0.0, (2..18).contains(&point));
        }
    }
}
