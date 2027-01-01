//! Cooling and warming of one piece by the air around it.
//!
//! The Biot number `h (V/A) / k` compares how easily heat leaves the surface
//! with how easily it reaches it. Up to [`UNIFORM_BIOT`] the piece has one
//! temperature, which follows `exp(-h A t / (m c))`. Above it, the temperature
//! inside is resolved.
//!
//! A uniform start and a constant air temperature allow a shortcut. The excess
//! temperature inside a box is exactly the product of three slabs, and inside a
//! cylinder that of a slab and an endless cylinder. The same holds for a tube,
//! whose inside meets the same air as its outside. So each shape needs only
//! one-dimensional profiles, and no grid over its volume.

use crate::Shape;
use crate::vector::{Vector, norm};

/// Largest Biot number at which a piece is given a single temperature.
pub(crate) const UNIFORM_BIOT: f64 = 0.1;

/// Cells from the middle to the surface of a profile.
const CELLS: usize = 60;

/// What is needed to cool a piece.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Setup {
    pub shape: Shape,
    pub mass: f64,
    pub conductivity: f64,
    pub specific_heat: f64,
    pub heat_transfer: f64,
    pub start_k: f64,
    pub air_k: f64,
}

impl Setup {
    pub fn biot(&self) -> f64 {
        self.heat_transfer * self.shape.volume() / self.shape.surface_area() / self.conductivity
    }

    fn capacity(&self) -> f64 {
        self.mass * self.specific_heat
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Cooling {
    setup: Setup,
    inside: Inside,
    to_air: f64,
}

/// Excess over the air temperature, as a fraction of the excess at the start.
#[derive(Clone, Debug)]
enum Inside {
    Uniform(f64),
    Profiles(Vec<Profile>),
}

impl Cooling {
    pub fn new(setup: Setup) -> Self {
        let inside = if setup.biot() <= UNIFORM_BIOT {
            Inside::Uniform(1.0)
        } else {
            let slab = |axis, length: f64| Profile::new(&setup, Direction::Slab(axis), length);
            Inside::Profiles(match setup.shape {
                Shape::Sphere { radius } => vec![Profile::new(&setup, Direction::Ball, radius)],
                Shape::Box { size: [x, y, z] } => {
                    vec![slab(0, 0.5 * x), slab(1, 0.5 * y), slab(2, 0.5 * z)]
                }
                Shape::Cylinder { radius, height } => vec![
                    Profile::new(&setup, Direction::Round, radius),
                    slab(2, 0.5 * height),
                ],
                Shape::Tube {
                    radius,
                    height,
                    wall,
                } => vec![
                    Profile::between(&setup, Direction::Round, radius - wall, radius),
                    slab(2, 0.5 * height),
                ],
                Shape::Shard { .. } => unreachable!("the cells of `field` cool a shard"),
            })
        };
        Self {
            setup,
            inside,
            to_air: 0.0,
        }
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    fn kelvin(&self, fraction: f64) -> f64 {
        self.setup.air_k + fraction * (self.setup.start_k - self.setup.air_k)
    }

    /// Average over the piece.
    pub fn mean(&self) -> f64 {
        self.kelvin(match &self.inside {
            Inside::Uniform(fraction) => *fraction,
            Inside::Profiles(profiles) => profiles.iter().map(Profile::mean).product(),
        })
    }

    pub fn at(&self, point: Vector) -> f64 {
        self.kelvin(match &self.inside {
            Inside::Uniform(fraction) => *fraction,
            Inside::Profiles(profiles) => profiles.iter().map(|p| p.at(point)).product(),
        })
    }

    /// Heat content now minus heat content at the start, in J.
    pub fn stored(&self) -> f64 {
        self.setup.capacity() * (self.mean() - self.setup.start_k)
    }

    /// Heat given to the air so far, in J. For a resolved piece this is the
    /// flow through the surface added up over time, so comparing it with
    /// [`Self::stored`] checks the calculation.
    pub fn to_air(&self) -> f64 {
        self.to_air
    }

    pub fn advance(&mut self, seconds: f64) {
        let setup = self.setup;
        if let Inside::Uniform(fraction) = &mut self.inside {
            let before = *fraction;
            let rate = setup.heat_transfer * setup.shape.surface_area() / setup.capacity();
            *fraction *= (-rate * seconds).exp();
            self.to_air += setup.capacity() * (setup.start_k - setup.air_k) * (before - *fraction);
            return;
        }
        let mut flow = self.outflow();
        let Inside::Profiles(profiles) = &mut self.inside else {
            return;
        };
        let mut profiles = std::mem::take(profiles);
        let limit = profiles.iter().map(Profile::step).fold(seconds, f64::min);
        let steps = (seconds / limit).ceil().max(1.0);
        let step = seconds / steps;
        for _ in 0..steps as u64 {
            for profile in &mut profiles {
                profile.advance(step);
            }
            let next = outflow(&setup, &profiles);
            self.to_air += 0.5 * step * (flow + next);
            flow = next;
        }
        self.inside = Inside::Profiles(profiles);
    }

    fn outflow(&self) -> f64 {
        match &self.inside {
            Inside::Uniform(_) => 0.0,
            Inside::Profiles(profiles) => outflow(&self.setup, profiles),
        }
    }
}

/// Heat leaving through the whole surface, in W.
fn outflow(setup: &Setup, profiles: &[Profile]) -> f64 {
    let per_area: f64 = (0..profiles.len())
        .map(|face| {
            let others: f64 = (0..profiles.len())
                .filter(|&other| other != face)
                .map(|other| profiles[other].mean())
                .product();
            let profile = &profiles[face];
            profile.loss() * others
        })
        .sum();
    setup.heat_transfer * (setup.start_k - setup.air_k) * setup.shape.volume() * per_area
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Direction {
    /// Between two parallel faces, along this axis.
    Slab(usize),
    /// From the axis of a cylinder to its round side.
    Round,
    /// From the centre of a ball to its surface.
    Ball,
}

/// Temperature from the middle (`0`), or from the inner side of a tube, to the
/// surface (`length`).
#[derive(Clone, Debug)]
struct Profile {
    direction: Direction,
    /// Where it starts.
    inner: f64,
    length: f64,
    cells: Vec<f64>,
    /// Cell volumes times density and specific heat.
    capacities: Vec<f64>,
    /// Heat flow per kelvin from each cell outwards, the last one to the air.
    links: Vec<f64>,
    /// The same from the first cell to the air on the inner side of a tube.
    inward: f64,
    diffusivity: f64,
    /// Surface temperature divided by that of the cell below it.
    surface_ratio: f64,
}

impl Profile {
    fn new(setup: &Setup, direction: Direction, length: f64) -> Self {
        Self::between(setup, direction, 0.0, length)
    }

    fn between(setup: &Setup, direction: Direction, inner: f64, length: f64) -> Self {
        let width = (length - inner) / CELLS as f64;
        let power = match direction {
            Direction::Slab(_) => 1,
            Direction::Round => 2,
            Direction::Ball => 3,
        };
        let edge = |cell: usize| inner + cell as f64 * width;
        let heat_per_volume = setup.mass / setup.shape.volume() * setup.specific_heat;
        let between = setup.conductivity / width;
        let half_cell = 2.0 * between;
        let to_air = setup.heat_transfer * half_cell / (setup.heat_transfer + half_cell);
        Self {
            direction,
            inner,
            length,
            cells: vec![1.0; CELLS],
            capacities: (0..CELLS)
                .map(|i| {
                    heat_per_volume * (edge(i + 1).powi(power) - edge(i).powi(power))
                        / f64::from(power)
                })
                .collect(),
            links: (1..=CELLS)
                .map(|i| edge(i).powi(power - 1) * if i == CELLS { to_air } else { between })
                .collect(),
            inward: if inner > 0.0 {
                inner.powi(power - 1) * to_air
            } else {
                0.0
            },
            diffusivity: setup.conductivity / heat_per_volume,
            surface_ratio: half_cell / (setup.heat_transfer + half_cell),
        }
    }

    /// A time step short enough to follow the fastest change between cells.
    fn step(&self) -> f64 {
        ((self.length - self.inner) / CELLS as f64).powi(2) / self.diffusivity
    }

    /// Temperature of its surface times the area of that, per volume.
    fn loss(&self) -> f64 {
        let faces = match self.direction {
            Direction::Slab(_) => 1.0,
            Direction::Round => 2.0,
            Direction::Ball => 3.0,
        };
        if self.inner > 0.0 {
            // Only a tube has an inner side.
            let sides = self.length * self.surface() + self.inner * self.inner_surface();
            return faces * sides / (self.length.powi(2) - self.inner.powi(2));
        }
        faces / self.length * self.surface()
    }

    fn mean(&self) -> f64 {
        let total: f64 = self.capacities.iter().sum();
        let sum: f64 = self
            .cells
            .iter()
            .zip(&self.capacities)
            .map(|(cell, capacity)| cell * capacity)
            .sum();
        sum / total
    }

    fn surface(&self) -> f64 {
        self.cells[CELLS - 1] * self.surface_ratio
    }

    fn inner_surface(&self) -> f64 {
        self.cells[0] * self.surface_ratio
    }

    fn at(&self, point: Vector) -> f64 {
        let distance = match self.direction {
            Direction::Slab(axis) => point[axis].abs(),
            Direction::Round => point[0].hypot(point[1]),
            Direction::Ball => norm(point),
        };
        // Cell values sit in the middle of each cell.
        let part = (distance - self.inner) / (self.length - self.inner);
        let position = part * CELLS as f64 - 0.5;
        if position <= 0.0 {
            if self.inner > 0.0 {
                let part = (-2.0 * position).min(1.0);
                return self.cells[0] * (1.0 - part) + self.inner_surface() * part;
            }
            return self.cells[0];
        }
        let cell = position as usize;
        if cell + 1 < CELLS {
            let part = position - cell as f64;
            return self.cells[cell] * (1.0 - part) + self.cells[cell + 1] * part;
        }
        let part = (2.0 * (position - (CELLS - 1) as f64)).clamp(0.0, 1.0);
        self.cells[CELLS - 1] * (1.0 - part) + self.surface() * part
    }

    /// One Crank–Nicolson step, solved by elimination from the middle outwards.
    fn advance(&mut self, seconds: f64) {
        let half = 0.5 * seconds;
        let inward = |i: usize| {
            if i == 0 {
                self.inward
            } else {
                self.links[i - 1]
            }
        };
        let mut upper = vec![0.0; CELLS];
        let mut next = vec![0.0; CELLS];
        for i in 0..CELLS {
            let (left, right) = (half * inward(i), half * self.links[i]);
            let old = self.cells[i];
            let from_left = if i == 0 { 0.0 } else { self.cells[i - 1] };
            let from_right = self.cells.get(i + 1).copied().unwrap_or(0.0);
            let known =
                self.capacities[i] * old + left * (from_left - old) + right * (from_right - old);
            let (previous_upper, previous) = if i == 0 {
                (0.0, 0.0)
            } else {
                (upper[i - 1], next[i - 1])
            };
            let pivot = self.capacities[i] + left + right - left * previous_upper;
            upper[i] = right / pivot;
            next[i] = (known + left * previous) / pivot;
        }
        for i in (0..CELLS - 1).rev() {
            next[i] += upper[i] * next[i + 1];
        }
        self.cells = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers chosen so that time is measured in `length² / diffusivity` and
    /// the Biot number over the full length equals the heat transfer.
    fn setup(shape: Shape, heat_transfer: f64) -> Setup {
        Setup {
            shape,
            mass: shape.volume(),
            conductivity: 1.0,
            specific_heat: 1.0,
            heat_transfer,
            start_k: 400.0,
            air_k: 300.0,
        }
    }

    /// Smallest root of an increasing function in an interval.
    fn root(mut low: f64, mut high: f64, f: impl Fn(f64) -> f64) -> f64 {
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if f(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }

    /// First terms of the published series for the temperature at `x`, with
    /// `Bi = h L / k` (Incropera and DeWitt, chapter 5).
    fn slab(biot: f64, time: f64, x: f64) -> f64 {
        use std::f64::consts::PI;
        (0..40)
            .map(|n| {
                let start = f64::from(n) * PI;
                let z = root(start, start + 0.5 * PI - 1e-12, |z| z * z.tan() - biot);
                4.0 * z.sin() / (2.0 * z + (2.0 * z).sin()) * (-z * z * time).exp() * (z * x).cos()
            })
            .sum()
    }

    fn ball(biot: f64, time: f64, r: f64) -> f64 {
        use std::f64::consts::PI;
        (0..40)
            .map(|n| {
                let start = f64::from(n) * PI;
                let z = root(start + 1e-9, start + PI - 1e-9, |z| {
                    1.0 - z * z.cos() / z.sin() - biot
                });
                4.0 * (z.sin() - z * z.cos()) / (2.0 * z - (2.0 * z).sin())
                    * (-z * z * time).exp()
                    * (z * r).sin()
                    / (z * r)
            })
            .sum()
    }

    fn assert_close(got: f64, expected: f64) {
        // In kelvin, of a starting excess of 100 K.
        assert!((got - expected).abs() < 0.05, "{got} instead of {expected}");
    }

    #[test]
    fn a_ball_matches_the_series_solution() {
        for biot in [0.5, 5.0, 50.0] {
            let mut cooling = Cooling::new(setup(Shape::Sphere { radius: 1.0 }, biot));
            cooling.advance(0.05);
            cooling.advance(0.15);
            for r in [0.01, 0.5, 1.0] {
                assert_close(
                    cooling.at([0.0, r, 0.0]),
                    300.0 + 100.0 * ball(biot, 0.2, r),
                );
            }
        }
    }

    #[test]
    fn a_box_matches_the_product_of_three_slabs() {
        let shape = Shape::Box {
            size: [2.0, 4.0, 1.0],
        };
        let mut cooling = Cooling::new(setup(shape, 2.0));
        cooling.advance(0.1);
        let expected = slab(2.0, 0.1, 0.3) * slab(4.0, 0.1 / 4.0, 0.5) * slab(1.0, 0.1 / 0.25, 0.8);
        assert_close(cooling.at([-0.3, 1.0, 0.4]), 300.0 + 100.0 * expected);
    }

    /// Mean excess of an endless cylinder for Bi = 1, Fo = 0.5: one term of the
    /// series, whose first root is 1.2558. Later terms are below 1e-4.
    #[test]
    fn a_long_cylinder_matches_the_series_solution() {
        let bessel = |order: i32, x: f64| {
            let steps = 2000;
            let width = std::f64::consts::PI / f64::from(steps);
            (0..steps)
                .map(|k| {
                    let t = (f64::from(k) + 0.5) * width;
                    (f64::from(order) * t - x * t.sin()).cos() * width / std::f64::consts::PI
                })
                .sum::<f64>()
        };
        let z = root(0.1, 2.0, |z| z * bessel(1, z) / bessel(0, z) - 1.0);
        assert!((z - 1.2558).abs() < 1e-4);
        let first = 2.0 / z * bessel(1, z) / (bessel(0, z).powi(2) + bessel(1, z).powi(2));
        let shape = Shape::Cylinder {
            radius: 1.0,
            height: 1000.0,
        };
        let mut cooling = Cooling::new(setup(shape, 1.0));
        cooling.advance(0.5);
        for r in [0.0, 0.6, 1.0] {
            let expected = first * (-z * z * 0.5).exp() * bessel(0, z * r);
            assert_close(cooling.at([r, 0.0, 0.0]), 300.0 + 100.0 * expected);
        }
    }

    /// Late in the cooling of an endless tube only the slowest wave is left. Its
    /// shape solves `f'' + f' / r + z² f = 0` with `f' = Bi f` on the inner and
    /// `f' = -Bi f` on the outer side, which is followed here in small steps.
    #[test]
    fn a_long_tube_matches_its_slowest_wave() {
        let (inner, outer, biot) = (0.4, 1.0, 2.0);
        let wave = |z: f64, to: f64| -> [f64; 2] {
            let steps = 2000;
            let step = (to - inner) / f64::from(steps);
            let slope = |r: f64, [f, d]: [f64; 2]| [d, -d / r - z * z * f];
            (0..steps).fold([1.0, biot], |now, k| {
                let r = inner + f64::from(k) * step;
                let ahead = |by: f64, s: [f64; 2]| [0, 1].map(|i| now[i] + by * step * s[i]);
                let a = slope(r, now);
                let b = slope(r + 0.5 * step, ahead(0.5, a));
                let c = slope(r + 0.5 * step, ahead(0.5, b));
                let d = slope(r + step, ahead(1.0, c));
                [0, 1].map(|i| now[i] + step / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]))
            })
        };
        let z = root(0.1, 4.0, |z| {
            let [f, d] = wave(z, outer);
            -d - biot * f
        });
        let mut cooling = Cooling::new(setup(
            Shape::Tube {
                radius: outer,
                height: 1000.0,
                wall: outer - inner,
            },
            biot,
        ));
        let above = |cooling: &Cooling, r: f64| cooling.at([0.0, r, 0.0]) - 300.0;
        cooling.advance(0.2);
        let early = above(&cooling, inner);
        for r in [0.55, 0.7, 0.9, outer] {
            let (got, expected) = (above(&cooling, r) / early, wave(z, r)[0]);
            assert!((got / expected - 1.0).abs() < 1e-3, "{r}: {got} {expected}");
        }
        cooling.advance(0.1);
        let (got, expected) = (above(&cooling, inner) / early, (-z * z * 0.1).exp());
        assert!((got / expected - 1.0).abs() < 1e-3, "{got} {expected}");
    }

    #[test]
    fn heat_through_the_surface_equals_the_heat_that_left() {
        for shape in [
            Shape::Sphere { radius: 1.0 },
            Shape::Box {
                size: [1.0, 2.0, 3.0],
            },
            Shape::Cylinder {
                radius: 0.7,
                height: 1.0,
            },
            Shape::Tube {
                radius: 0.9,
                height: 1.0,
                wall: 0.6,
            },
        ] {
            let mut cooling = Cooling::new(setup(shape, 3.0));
            assert!(matches!(cooling.inside, Inside::Profiles(_)));
            cooling.advance(0.2);
            let (left, stored) = (cooling.to_air(), cooling.stored());
            assert!(stored < 0.0);
            assert!((left + stored).abs() < 1e-3 * left, "{left} {stored}");
        }
    }

    /// Both treatments must agree where one takes over from the other.
    #[test]
    fn the_two_treatments_meet() {
        // V/A is a third of the radius, so these Biot numbers straddle 0.1.
        let shape = Shape::Sphere { radius: 1.0 };
        let mut simple = Cooling::new(setup(shape, 0.2999));
        let mut detailed = Cooling::new(setup(shape, 0.3001));
        assert!(matches!(simple.inside, Inside::Uniform(_)));
        assert!(matches!(detailed.inside, Inside::Profiles(_)));
        simple.advance(1.0);
        detailed.advance(1.0);
        assert!((simple.mean() - detailed.mean()).abs() < 2.5);
    }

    #[test]
    fn a_cold_piece_warms_up_and_never_passes_the_air() {
        let mut cooling = Cooling::new(Setup {
            start_k: 250.0,
            ..setup(Shape::Sphere { radius: 1.0 }, 10.0)
        });
        let mut last = 250.0;
        for _ in 0..50 {
            cooling.advance(0.02);
            assert!(cooling.mean() > last && cooling.mean() < 300.0);
            last = cooling.mean();
        }
        assert!(cooling.to_air() < 0.0);
    }
}
