//! Walls of tubes and shards that give way where they are hit.
//!
//! A wall is a thin round shell. Its shifts along the axis, around it and out of
//! it are sums of smooth functions: polynomials along the axis, and around it
//! waves for a tube and polynomials for a shard. The energy of stretching and
//! bending after Love and Sanders then gives the vibrations of the wall, with
//! truly free edges, or with one end held by glue. A hit pushes these vibrations,
//! and they give the stress everywhere.
//!
//! Three things are added to that:
//!
//! - The hit and the wall are followed together, because a wall that gives way
//!   takes the force off its own contact; see [`meet`].
//! - The stress right below a small contact is sharper than smooth functions can
//!   show. The rest comes from the formulas for a plate, inside it and at its edge
//!   (Westergaard).
//! - A crack runs through the whole wall once two things have happened: the
//!   stress has reached the strength somewhere, and the bent wall holds the energy
//!   that the crack needs. It runs along or across, whichever way the stress pulls
//!   harder.

mod vibrations;

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use crate::Shape;
use crate::inside::{Site, bar_axes, extent};
use crate::object::Object;
use crate::press::{Law, duration};
use crate::vector::{Vector, add, cross, dot, norm, rotate, scale, sub, unrotate};

/// Polynomials along the axis, and around it for a narrow shard and for each
/// radian more.
const ALONG: usize = 9;
const AROUND: f64 = 9.0;
const PER_RADIAN: f64 = 1.5;
/// Waves around a tube.
const WAVES: usize = 12;
/// Places around the wall where its stress is looked at, besides those where it
/// is hit.
const TURNS: usize = 16;
/// Steps of a hit on a stiff wall.
const PER_HIT: f64 = 200.0;
/// The longest hit, as a multiple of one on a stiff wall.
const LONGEST: f64 = 12.0;
/// How often the stress is looked at during a hit, and in one period of the
/// slowest vibration after it.
const LOOKS: f64 = 50.0;
/// Smallest width and height of a part of a wall, as a multiple of its thickness.
/// Something smaller is no thin wall, and the formulas here do not hold for it.
pub(crate) const LEAST: f64 = 4.0;
/// Most steps for several contacts of very different duration.
const MOST_STEPS: f64 = 2_000.0;
/// Vibrations that turn by more than this in a step just follow the force.
const QUICK: f64 = 0.5;

/// Dimensions of a wall in m, and what it is made of as far as its shape under
/// load depends on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Form {
    /// To the middle of the wall.
    pub radius: f64,
    pub height: f64,
    pub thickness: f64,
    /// Angle of a shard, or `None` for a tube.
    pub arc: Option<f64>,
    /// Whether the lower end is held.
    pub held: bool,
    pub poisson: f64,
}

impl Form {
    /// Length around the wall.
    pub fn girth(&self) -> f64 {
        self.radius * self.arc.unwrap_or(TAU)
    }

    fn half_arc(&self) -> f64 {
        0.5 * self.arc.unwrap_or(TAU)
    }
}

/// Stiffness and weight of the material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stuff {
    pub modulus: f64,
    pub density: f64,
}

/// One shift of the wall: along the axis, around it, or outwards.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shift {
    Up,
    Round,
    Out,
}

/// A part of a strain: a shift, how often it is differentiated along and around
/// the wall, and a factor.
type Term = (Shift, usize, usize, f64);

/// One shift with one function along the wall and one around it.
#[derive(Clone, Copy, Debug)]
struct Part {
    shift: Shift,
    along: usize,
    around: usize,
}

/// Vibrations that share the same functions.
#[derive(Clone, Debug)]
struct Block {
    parts: Vec<Part>,
    /// For each vibration, how much of each part is in it.
    modes: Vec<Vec<f64>>,
}

/// Force and moment in the wall for each metre of a cut: around, along and
/// sheared, first the forces and then the moments.
type Tension = [f64; 6];

/// A wall with its vibrations, for a material whose stiffness and density are 1.
#[derive(Clone, Debug)]
pub(crate) struct Wall {
    pub form: Form,
    blocks: Vec<Block>,
    /// Squares of the frequencies, in the order of the blocks.
    squares: Vec<f64>,
    /// Where the stress is looked at, and what each vibration does there.
    places: Vec<([f64; 2], Vec<Tension>)>,
    /// More than any stress, times the square of the thickness, that a force of
    /// 1 N can cause.
    most: f64,
}

/// Where a wall is pushed and how.
#[derive(Clone, Debug)]
pub(crate) struct Push {
    /// Angles and heights of the points that the solver reports.
    pub at: Vec<[f64; 2]>,
    /// Where the force is really passed on, with its share there in N: along the
    /// axis, around it and outwards, at the hardest moment.
    pub spots: Vec<([f64; 2], Vector)>,
    /// Radius of the area that touches at each spot, in m.
    pub patch: f64,
    pub course: Course,
}

/// How a force rises and falls.
#[derive(Clone, Debug)]
pub(crate) struct Course {
    /// Time in s between two values.
    step: f64,
    /// Force as a part of its highest value.
    force: Vec<f64>,
    /// Part of the whole impulse that has passed at the end of each step.
    passed: Vec<f64>,
}

impl Course {
    /// Half a sine wave.
    pub fn wave(seconds: f64) -> Self {
        let count = PER_HIT as usize;
        let part = |k: f64| PI * k / count as f64;
        Self {
            step: seconds / count as f64,
            force: (0..count).map(|k| part(k as f64 + 0.5).sin()).collect(),
            passed: (1..=count)
                .map(|k| 0.5 * (1.0 - part(k as f64).cos()))
                .collect(),
        }
    }

    /// Part of the impulse that the whole course passes.
    pub fn whole(&self) -> f64 {
        self.passed.last().copied().unwrap_or(0.0)
    }

    pub fn seconds(&self) -> f64 {
        self.step * self.force.len() as f64
    }

    fn at(&self, time: f64) -> f64 {
        self.force
            .get((time / self.step) as usize)
            .copied()
            .unwrap_or(0.0)
    }

    fn passed(&self, time: f64) -> f64 {
        let last = self.passed.len() - 1;
        self.passed[((time / self.step) as usize).min(last)]
    }
}

/// What a wall can take.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    /// Strength when it is pulled and when it is bent, in Pa.
    pub tension: f64,
    pub bending: f64,
    /// It bends for good and does not crack.
    pub ductile: bool,
    /// Energy in J/m² of a crack, if known.
    pub crack: Option<f64>,
    /// The most that the hit can give, in J.
    pub budget: f64,
    /// Whether it may crack along and across the axis.
    pub ways: [bool; 2],
}

/// The hardest load of a wall during a hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Verdict {
    /// As a part of the strength.
    pub share: f64,
    tension: Tension,
    pub place: [f64; 2],
    /// A crack here runs along the axis and not across it.
    pub lengthwise: bool,
    pub crack: Option<Crack>,
    /// How far a crack got, as a part of the energy that a whole one needs.
    pub cracked: f64,
}

/// A crack through the whole wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Crack {
    pub place: [f64; 2],
    pub lengthwise: bool,
    /// Part of the push that had passed, and the time since the start of the hit.
    pub passed: f64,
    pub after: f64,
    /// Energy in J that it took, if known.
    pub energy: Option<f64>,
}

/// Legendre polynomial number `n` with its first two derivatives.
fn legendre(count: usize, x: f64) -> Vec<Vector> {
    let mut all = vec![[1.0, 0.0, 0.0], [x, 1.0, 0.0]];
    for n in 1..count {
        let (k, [a, b]) = (n as f64, [all[n - 1], all[n]]);
        let next = ((2.0 * k + 1.0) * x * b[0] - k * a[0]) / (k + 1.0);
        let slope = a[1] + (2.0 * k + 1.0) * b[0];
        let bend = a[2] + (2.0 * k + 1.0) * b[1];
        all.push([next, slope, bend]);
    }
    all.truncate(count);
    all
}

/// Points between -1 and 1 with weights that integrate a polynomial exactly
/// (Gauss).
fn gauss(count: usize) -> Vec<(f64, f64)> {
    (0..count)
        .map(|k| {
            let mut x = (PI * (k as f64 + 0.75) / (count as f64 + 0.5)).cos();
            for _ in 0..50 {
                let [value, slope, _] = legendre(count + 1, x)[count];
                x -= value / slope;
            }
            let slope = legendre(count + 1, x)[count][1];
            (x, 2.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// Integrals of the products of two functions, differentiated up to twice each.
fn products(functions: impl Fn(f64) -> Vec<Vector>, points: &[(f64, f64)]) -> [Vec<Vec<f64>>; 9] {
    let values: Vec<(Vec<Vector>, f64)> = points.iter().map(|&(x, w)| (functions(x), w)).collect();
    let count = values[0].0.len();
    std::array::from_fn(|pair| {
        let (a, b) = (pair / 3, pair % 3);
        let entry = |i: usize, j: usize| values.iter().map(|(f, w)| w * f[i][a] * f[j][b]).sum();
        (0..count)
            .map(|i| (0..count).map(|j| entry(i, j)).collect())
            .collect()
    })
}

impl Form {
    fn functions_around(&self) -> usize {
        match self.arc {
            None => 2 * WAVES + 1,
            Some(arc) => (AROUND + PER_RADIAN * arc).round() as usize,
        }
    }

    /// Functions along the wall at this height, with a mean square that makes
    /// the mass of each part 1.
    fn along(&self, z: f64) -> Vec<Vector> {
        let inner = 2.0 / self.height;
        let mut all = legendre(ALONG, inner * z);
        for (n, function) in all.iter_mut().enumerate() {
            let size = ((2 * n + 1) as f64 / (self.height * self.thickness)).sqrt();
            *function = [
                size * function[0],
                size * inner * function[1],
                size * inner * inner * function[2],
            ];
        }
        all
    }

    /// Functions around the wall, differentiated by the angle.
    fn around(&self, angle: f64) -> Vec<Vector> {
        let count = self.functions_around();
        if let Some(arc) = self.arc {
            let inner = 2.0 / arc;
            let mut all = legendre(count, inner * angle);
            for (n, function) in all.iter_mut().enumerate() {
                let size = ((2 * n + 1) as f64 / (arc * self.radius)).sqrt();
                *function = [
                    size * function[0],
                    size * inner * function[1],
                    size * inner * inner * function[2],
                ];
            }
            return all;
        }
        let size = 1.0 / (PI * self.radius).sqrt();
        (0..count)
            .map(|n| {
                let wave = n.div_ceil(2) as f64;
                let (sin, cos) = (wave * angle).sin_cos();
                match n {
                    0 => [size * 0.5_f64.sqrt(), 0.0, 0.0],
                    _ if n % 2 == 1 => [cos, -wave * sin, -wave * wave * cos].map(|v| size * v),
                    _ => [sin, wave * cos, -wave * wave * sin].map(|v| size * v),
                }
            })
            .collect()
    }

    /// Stretch around, along and sheared, then the same for the curvature.
    fn strains(&self) -> [Vec<Term>; 6] {
        use Shift::{Out, Round, Up};
        let bend = 1.0 / self.radius;
        [
            vec![(Round, 0, 1, bend), (Out, 0, 0, bend)],
            vec![(Up, 1, 0, 1.0)],
            vec![(Up, 0, 1, bend), (Round, 1, 0, 1.0)],
            vec![(Round, 0, 1, bend * bend), (Out, 0, 2, -bend * bend)],
            vec![(Out, 2, 0, -1.0)],
            vec![
                (Out, 1, 1, -2.0 * bend),
                (Round, 1, 0, 1.5 * bend),
                (Up, 0, 1, -0.5 * bend * bend),
            ],
        ]
    }

    /// How far from the middle a crack may run, as an angle and as a height. It
    /// leaves at least [`LEAST`] times the thickness on both sides. What would come
    /// off closer to an edge is a chip, not a part.
    fn room(&self) -> [f64; 2] {
        let least = LEAST * self.thickness;
        let around = match self.arc {
            None => f64::INFINITY,
            Some(arc) => 0.5 * arc - least / self.radius,
        };
        [around, 0.5 * self.height - least]
    }

    /// Heights at which the stress is looked at: both ends, the last ones where a
    /// crack across the axis may run, and some between them. At an end that is
    /// held, the glue has its own strength.
    fn levels(&self) -> Vec<f64> {
        let (end, last) = (0.5 * self.height, self.room()[1]);
        let mut levels = vec![0.0, 0.5 * end, -0.5 * end, end];
        if !self.held {
            levels.push(-end);
        }
        if last > 0.0 {
            levels.extend([last, -last]);
        }
        levels
    }

    /// The same around the wall.
    fn angles(&self) -> Vec<f64> {
        let half = self.half_arc();
        let last = self.room()[0];
        let count = if self.arc.is_some() { TURNS - 1 } else { TURNS };
        let even = (0..TURNS).map(|k| half * (2.0 * k as f64 / count as f64 - 1.0));
        let mut angles: Vec<f64> = even.collect();
        if self.arc.is_some() && last > 0.0 {
            angles.extend([last, -last]);
        }
        angles
    }

    /// Stiffness towards stretching and towards bending.
    fn stiffness(&self) -> [f64; 2] {
        let plate = self.thickness / (1.0 - self.poisson * self.poisson);
        [plate, plate * self.thickness * self.thickness / 12.0]
    }

    /// Size of the smallest spot that the functions can show.
    fn finest(&self) -> f64 {
        let around = self.girth() / self.functions_around() as f64;
        0.85 * around.max(self.height / ALONG as f64)
    }

    /// Parts that never act on each other, because one is even where the other
    /// is odd.
    fn groups(&self) -> Vec<Vec<Part>> {
        let mut groups: BTreeMap<[usize; 3], Vec<Part>> = BTreeMap::new();
        for shift in [Shift::Up, Shift::Round, Shift::Out] {
            for along in 0..ALONG {
                for around in 0..self.functions_around() {
                    let (wave, odd) = match self.arc {
                        None => (
                            around.div_ceil(2),
                            usize::from(around > 0 && around % 2 == 0),
                        ),
                        Some(_) => (0, around % 2),
                    };
                    let odd = odd ^ usize::from(shift == Shift::Round);
                    let level = if self.held {
                        0
                    } else {
                        (along % 2) ^ usize::from(shift == Shift::Up)
                    };
                    let part = Part {
                        shift,
                        along,
                        around,
                    };
                    groups.entry([wave, odd, level]).or_default().push(part);
                }
            }
        }
        groups.into_values().collect()
    }
}

impl Wall {
    /// Work out the vibrations, or `None` if that fails.
    pub fn new(form: Form) -> Option<Self> {
        let points = |half: f64, count: usize| -> Vec<(f64, f64)> {
            let scaled = |(x, weight): (f64, f64)| (half * x, half * weight);
            gauss(count).into_iter().map(scaled).collect()
        };
        let along = products(|z| form.along(z), &points(0.5 * form.height, ALONG + 1));
        let turns = if form.arc.is_some() {
            points(form.half_arc(), form.functions_around() + 1)
        } else {
            let count = 4 * WAVES + 4;
            let part = TAU / count as f64;
            (0..count).map(|k| (part * k as f64, part)).collect()
        };
        let around = products(|angle| form.around(angle), &turns);
        let strains = form.strains();
        let [stretch, bend] = form.stiffness();
        // Pairs of strains that work together, and how much.
        let nu = form.poisson;
        let mut pairs = Vec::new();
        for (first, stiffness) in [(0, stretch), (3, bend)] {
            pairs.extend([
                (first, first, stiffness),
                (first + 1, first + 1, stiffness),
                (first, first + 1, nu * stiffness),
                (first + 1, first, nu * stiffness),
                (first + 2, first + 2, 0.5 * (1.0 - nu) * stiffness),
            ]);
        }
        // Much stiffer than the wall itself.
        let hold = 1e3 * form.thickness / form.height;
        let end = form.along(-0.5 * form.height);

        let mut blocks = Vec::new();
        let mut squares = Vec::new();
        for parts in form.groups() {
            let entry = |a: &Part, b: &Part| {
                let mut sum = 0.0;
                for &(first, second, stiffness) in &pairs {
                    for &(shift, up, turn, factor) in &strains[first] {
                        if shift != a.shift {
                            continue;
                        }
                        for &(other, up_2, turn_2, factor_2) in &strains[second] {
                            if other == b.shift {
                                sum += stiffness
                                    * factor
                                    * factor_2
                                    * along[3 * up + up_2][a.along][b.along]
                                    * around[3 * turn + turn_2][a.around][b.around];
                            }
                        }
                    }
                }
                if form.held && a.shift == b.shift {
                    let (a_end, b_end) = (end[a.along], end[b.along]);
                    let mut edge = a_end[0] * b_end[0];
                    if a.shift == Shift::Out {
                        edge += form.thickness.powi(2) * a_end[1] * b_end[1];
                    }
                    sum += hold * edge * around[0][a.around][b.around];
                }
                form.radius * sum
            };
            let matrix: Vec<Vec<f64>> = parts
                .iter()
                .map(|a| parts.iter().map(|b| entry(a, b)).collect())
                .collect();
            let (values, modes) = vibrations::symmetric(matrix)?;
            squares.extend(values);
            blocks.push(Block { parts, modes });
        }
        if !form.held {
            // Moving and turning as a whole takes no force.
            let mut order: Vec<usize> = (0..squares.len()).collect();
            order.sort_by(|&a, &b| squares[a].total_cmp(&squares[b]));
            let mut rigid = order[..6].to_vec();
            rigid.sort_unstable();
            for &number in rigid.iter().rev() {
                squares.remove(number);
                let mut inside = number;
                for block in &mut blocks {
                    if inside < block.modes.len() {
                        block.modes.remove(inside);
                        break;
                    }
                    inside -= block.modes.len();
                }
            }
        }
        let mut wall = Self {
            form,
            blocks,
            squares,
            places: Vec::new(),
            most: 0.0,
        };
        for z in form.levels() {
            for angle in form.angles() {
                wall.places.push(([angle, z], wall.tensions([angle, z])));
            }
        }
        wall.most = wall.bound();
        Some(wall)
    }

    /// See `most`. A vibration that is pushed for a while gets at most twice as
    /// far as under a steady push. All of them are taken at their worst.
    fn bound(&self) -> f64 {
        let thick = self.form.thickness;
        let count = self.squares.len();
        let (mut push, mut load) = (vec![0.0_f64; count], vec![0.0_f64; count]);
        for (at, tensions) in &self.places {
            for (k, shift) in self.shifts(*at).iter().enumerate() {
                push[k] = push[k].max(shift.iter().map(|x| x * x).sum::<f64>().sqrt());
            }
            for (k, t) in tensions.iter().enumerate() {
                let sum: f64 = (0..3)
                    .map(|i| thick * t[i].abs() + 6.0 * t[i + 3].abs())
                    .sum();
                load[k] = load[k].max(sum);
            }
        }
        let smooth: f64 = (0..count)
            .map(|k| 2.0 * push[k] * load[k] / self.squares[k])
            .sum();
        // The formulas for a small contact at an edge, as sharp as they get.
        let sharp = 6.0 * (2.0 * self.form.finest() / (0.3 * thick)).ln().max(1.0);
        smooth + sharp
    }

    /// More than the share of the strength that these pushes can reach.
    pub fn at_most(&self, bounds: &Bounds, pushes: &[Push]) -> f64 {
        let force: f64 = pushes.iter().map(Push::size).sum();
        let weakest = bounds.tension.min(bounds.bending);
        force * self.most / (self.form.thickness.powi(2) * weakest)
    }

    /// What a sum of terms is at a place, for each vibration.
    fn each<const N: usize>(&self, at: [f64; 2], sums: &[Vec<Term>; N]) -> Vec<[f64; N]> {
        self.join(&self.form.along(at[1]), &self.form.around(at[0]), sums)
    }

    /// The same for values of the functions along and around the wall.
    fn join<const N: usize>(
        &self,
        up: &[Vector],
        turn: &[Vector],
        sums: &[Vec<Term>; N],
    ) -> Vec<[f64; N]> {
        let mut all = Vec::with_capacity(self.squares.len());
        for block in &self.blocks {
            let parts: Vec<[f64; N]> = block
                .parts
                .iter()
                .map(|part| {
                    std::array::from_fn(|k| {
                        sums[k]
                            .iter()
                            .filter(|term| term.0 == part.shift)
                            .map(|&(_, a, b, factor)| {
                                factor * up[part.along][a] * turn[part.around][b]
                            })
                            .sum()
                    })
                })
                .collect();
            for mode in &block.modes {
                let mut sum = [0.0; N];
                for (amount, part) in mode.iter().zip(&parts) {
                    for k in 0..N {
                        sum[k] += amount * part[k];
                    }
                }
                all.push(sum);
            }
        }
        all
    }

    /// Shifts at a place for each vibration: up, round and out.
    fn shifts(&self, at: [f64; 2]) -> Vec<Vector> {
        let shift = |shift| vec![(shift, 0, 0, 1.0)];
        self.each(at, &[Shift::Up, Shift::Round, Shift::Out].map(shift))
    }

    fn tensions(&self, at: [f64; 2]) -> Vec<Tension> {
        let [stretch, bend] = self.form.stiffness();
        let nu = self.form.poisson;
        let mut all = self.each(at, &self.form.strains());
        for [a, b, shear, c, d, twist] in &mut all {
            (*a, *b) = (stretch * (*a + nu * *b), stretch * (*b + nu * *a));
            (*c, *d) = (bend * (*c + nu * *d), bend * (*d + nu * *c));
            *shear *= 0.5 * (1.0 - nu) * stretch;
            *twist *= 0.5 * (1.0 - nu) * bend;
        }
        all
    }

    /// How a force at a place pushes each vibration.
    fn drive(&self, at: [f64; 2], force: Vector) -> Vec<f64> {
        let shifts = self.shifts(at).into_iter();
        shifts
            .map(|shift| (0..3).map(|k| shift[k] * force[k]).sum())
            .collect()
    }

    /// The same for forces at several places.
    fn drives(&self, spots: &[([f64; 2], Vector)]) -> Vec<f64> {
        let mut drive = vec![0.0; self.squares.len()];
        for (at, force) in spots {
            for (sum, part) in drive.iter_mut().zip(self.drive(*at, *force)) {
                *sum += part;
            }
        }
        drive
    }

    /// What the smooth functions miss below a small contact, for an outward force
    /// of 1 N: they spread it over a spot of their own size.
    fn sharper(&self, at: [f64; 2], patch: f64) -> Tension {
        let form = &self.form;
        let wide = form.finest();
        let half = [form.half_arc(), 0.5 * form.height];
        // The spot, as far as it lies on the wall.
        let ends = [wide / form.radius, wide];
        let span = |k: usize| {
            if k == 0 && form.arc.is_none() {
                [at[0] - ends[0], at[0] + ends[0]]
            } else {
                [
                    (at[k] - ends[k]).max(-half[k]),
                    (at[k] + ends[k]).min(half[k]),
                ]
            }
        };
        // The functions are products, so each direction has its own mean.
        let spots = gauss(4);
        let mean = |k: usize, functions: &dyn Fn(f64) -> Vec<Vector>| {
            let [low, high] = span(k);
            let mut sum: Vec<Vector> = Vec::new();
            for (x, weight) in &spots {
                let there = functions(0.5 * (low + high) + 0.5 * (high - low) * x);
                sum.resize(there.len(), [0.0; 3]);
                for (sum, value) in sum.iter_mut().zip(there) {
                    sum[0] += 0.5 * weight * value[0];
                }
            }
            sum
        };
        let turn = mean(0, &|angle| form.around(angle));
        let up = mean(1, &|z| form.along(z));
        let spread = self.join(&up, &turn, &[vec![(Shift::Out, 0, 0, 1.0)]]);
        let point = self.drive(at, [0.0, 0.0, 1.0]);
        let mut sum = [0.0; 6];
        for (k, tension) in self.tensions(at).iter().enumerate() {
            let moved = (spread[k][0] - point[k]) / self.squares[k];
            for (sum, tension) in sum.iter_mut().zip(tension) {
                *sum += moved * tension;
            }
        }
        // A plate that is pressed on a small circle carries less at its middle
        // than a thin one would, because the load spreads through it.
        let thick = form.thickness;
        let small = if patch < 1.724 * thick {
            (1.6 * patch * patch + thick * thick).sqrt() - 0.675 * thick
        } else {
            patch
        };
        // A square spot does the same as a circle of this radius.
        let wide = 1.14 * wide;
        let missing = |from: f64| (wide / from).ln().max(0.0);
        let nu = form.poisson;
        let inside = (1.0 + nu) / (4.0 * PI);
        let beside = 2.0 * (1.0 + nu) / (PI * (3.0 + nu)) - inside;
        let mut free = [f64::INFINITY; 2];
        if form.arc.is_some() {
            free[0] = (half[0] - at[0].abs()) * form.radius;
        }
        free[1] = if form.held {
            half[1] - at[1]
        } else {
            half[1] - at[1].abs()
        };
        // A free edge nearby doubles the load along it and takes away the load
        // across it.
        let [side, end] = free.map(|away| missing(small.max(2.0 * away)));
        sum[3] += inside * (missing(small) - side) + beside * end;
        sum[4] += inside * (missing(small) - end) + beside * side;
        sum
    }

    /// Slowest vibration, in s for one turn of it.
    fn period(&self, stuff: Stuff) -> f64 {
        let slowest = self.squares.iter().copied().fold(f64::INFINITY, f64::min);
        TAU / (slowest * stuff.modulus / stuff.density).sqrt()
    }

    /// Follow the wall through a hit and see what it does to it.
    pub fn judge(&self, stuff: Stuff, bounds: &Bounds, pushes: &[Push]) -> Option<Verdict> {
        let hit = pushes
            .iter()
            .map(|push| push.course.seconds())
            .fold(0.0, f64::max);
        if hit <= 0.0 {
            return None;
        }
        let drives: Vec<Vec<f64>> = pushes.iter().map(|p| self.drives(&p.spots)).collect();
        // The places that are hit, with what a force there adds.
        let mut struck = Vec::new();
        for (number, push) in pushes.iter().enumerate() {
            for (at, force) in &push.spots {
                let more = self.sharper(*at, push.patch).map(|value| value * force[2]);
                struck.push((number, *at, self.tensions(*at), more));
            }
            for &at in &push.at {
                if push.spots.iter().all(|(spot, _)| *spot != at) {
                    struck.push((number, at, self.tensions(at), [0.0; 6]));
                }
            }
        }
        let period = self.period(stuff);
        let mut judge = Judge {
            wall: self,
            bounds,
            struck,
            hardest: None,
            started: [None; 2],
            crack: None,
            cracked: 0.0,
        };
        let step = pushes
            .iter()
            .map(|push| push.course.step)
            .fold(f64::INFINITY, f64::min)
            .max(hit / MOST_STEPS);
        // Contacts at the same moment pass their pushes side by side.
        let hardest = pushes.iter().max_by(|a, b| a.size().total_cmp(&b.size()));
        let passed = |time: f64| hardest.map_or(1.0, |push| push.course.passed(time - 0.5 * step));
        let mut bell = Bell::new(self, stuff, step);
        let (mut time, mut next) = (0.0, 0.0);
        while time < hit {
            let forces: Vec<f64> = pushes
                .iter()
                .map(|push| push.course.at(time + 0.5 * step))
                .collect();
            let drive = |k: usize| -> f64 {
                drives
                    .iter()
                    .zip(&forces)
                    .map(|(drive, force)| drive[k] * force)
                    .sum()
            };
            bell.step(&drive);
            time += step;
            if time < next {
                continue;
            }
            next = time + hit / LOOKS;
            judge.look(&bell, &forces, stuff.modulus, passed(time), time);
        }
        let quiet = vec![0.0; pushes.len()];
        for look in 1..=LOOKS as usize {
            let later = period * look as f64 / LOOKS;
            let bell = bell.after(later);
            judge.look(&bell, &quiet, stuff.modulus, passed(time), time + later);
        }
        judge.finish()
    }
}

impl Push {
    fn size(&self) -> f64 {
        self.spots.iter().map(|(_, force)| norm(*force)).sum()
    }
}

impl Bounds {
    /// Load on the more strained face as a part of the strength, and whether it
    /// pulls harder around the axis than along it. `spread` changes the strength.
    fn share(&self, tension: &Tension, thickness: f64, spread: [f64; 2]) -> (f64, bool) {
        let (pull, bend) = (self.tension + spread[0], self.bending + spread[1]);
        let mut worst = (0.0_f64, true);
        for face in [1.0, -1.0] {
            let [around, along, shear] = [0, 1, 2].map(|k| {
                tension[k] / (thickness * pull)
                    + face * 6.0 * tension[k + 3] / (thickness * thickness * bend)
            });
            let share = if self.ductile {
                (around * around + along * along - around * along + 3.0 * shear * shear).sqrt()
            } else {
                0.5 * (around + along) + (0.5 * (around - along)).hypot(shear)
            };
            if share > worst.0 {
                worst = (share, around >= along);
            }
        }
        worst
    }
}

impl Verdict {
    /// Share for other values of the strength in tension and in bending.
    pub fn with(&self, bounds: &Bounds, thickness: f64, spread: [f64; 2]) -> f64 {
        bounds.share(&self.tension, thickness, spread).0
    }
}

struct Judge<'a> {
    wall: &'a Wall,
    bounds: &'a Bounds,
    /// Places that are hit: the number of the push, the angle and height, and
    /// what its force adds there.
    struck: Vec<(usize, [f64; 2], Vec<Tension>, Tension)>,
    hardest: Option<Verdict>,
    /// Where the strength was reached first, for cracks along and across.
    started: [Option<[f64; 2]>; 2],
    crack: Option<Crack>,
    cracked: f64,
}

impl Judge<'_> {
    fn look(&mut self, bell: &Bell<'_>, forces: &[f64], modulus: f64, passed: f64, after: f64) {
        let sum = |tensions: &[Tension]| {
            let mut sum = [0.0; 6];
            for (moved, tension) in bell.moved.iter().zip(tensions) {
                for k in 0..6 {
                    sum[k] += moved * tension[k];
                }
            }
            sum.map(|value| value * modulus)
        };
        let form = &self.wall.form;
        let mut now: [Option<(f64, [f64; 2])>; 2] = [None; 2];
        let room = form.room().map(|far| far * (1.0 + 1e-9));
        let mut see = |place: [f64; 2], tension: Tension| {
            let (share, lengthwise) = self.bounds.share(&tension, form.thickness, [0.0; 2]);
            let way = usize::from(!lengthwise);
            if !self.bounds.ways[way] || place[way].abs() > room[way] {
                return;
            }
            if now[way].is_none_or(|(known, _)| share > known) {
                now[way] = Some((share, place));
            }
            if self.hardest.is_none_or(|known| share > known.share) {
                self.hardest = Some(Verdict {
                    share,
                    tension,
                    place,
                    lengthwise,
                    crack: None,
                    cracked: 0.0,
                });
            }
        };
        for (place, tensions) in &self.wall.places {
            see(*place, sum(tensions));
        }
        for (number, place, tensions, more) in &self.struck {
            let mut tension = sum(tensions);
            for k in 0..6 {
                tension[k] += forces[*number] * more[k];
            }
            see(*place, tension);
        }
        if self.bounds.ductile || self.crack.is_some() {
            return;
        }
        let energy = bell.energy(modulus);
        for (way, now) in now.into_iter().enumerate() {
            if let Some((share, place)) = now
                && share >= 1.0
            {
                self.started[way].get_or_insert(place);
            }
            let Some(place) = self.started[way] else {
                continue;
            };
            let length = if way == 0 { form.height } else { form.girth() };
            let needs = self
                .bounds
                .crack
                .map(|crack| crack * form.thickness * length);
            let part = needs.map_or(1.0, |needs| energy.min(self.bounds.budget) / needs);
            self.cracked = self.cracked.max(part.min(1.0));
            if part >= 1.0 && self.crack.is_none() {
                self.crack = Some(Crack {
                    place,
                    lengthwise: way == 0,
                    passed,
                    after,
                    energy: needs,
                });
            }
        }
    }

    fn finish(self) -> Option<Verdict> {
        Some(Verdict {
            crack: self.crack,
            cracked: self.cracked,
            ..self.hardest?
        })
    }
}

/// The vibrations of a wall as they go.
#[derive(Clone)]
struct Bell<'a> {
    wall: &'a Wall,
    /// For each vibration: how far it is out, and how fast it moves.
    moved: Vec<f64>,
    speed: Vec<f64>,
    /// Cosine and sine of its turn in a step, its frequency, and how far a steady
    /// push of 1 N moves it. A quick one has no cosine.
    turns: Vec<(Option<[f64; 2]>, f64, f64)>,
}

impl<'a> Bell<'a> {
    fn new(wall: &'a Wall, stuff: Stuff, step: f64) -> Self {
        let count = wall.squares.len();
        let turns = wall.squares.iter().map(|square| {
            let quickness = (square * stuff.modulus / stuff.density).sqrt();
            let (sin, cos) = (quickness * step).sin_cos();
            let slow = quickness * step < QUICK;
            (
                slow.then_some([cos, sin]),
                quickness,
                1.0 / (square * stuff.modulus),
            )
        });
        Self {
            turns: turns.collect(),
            wall,
            moved: vec![0.0; count],
            speed: vec![0.0; count],
        }
    }

    /// One step under a steady push. It is exact for each vibration.
    fn step(&mut self, drive: &impl Fn(usize) -> f64) {
        for (k, &(turn, quickness, gives)) in self.turns.iter().enumerate() {
            let rest = drive(k) * gives;
            let Some([cos, sin]) = turn else {
                self.moved[k] = rest;
                continue;
            };
            let (off, speed) = (self.moved[k] - rest, self.speed[k]);
            self.moved[k] = rest + off * cos + speed / quickness * sin;
            self.speed[k] = speed * cos - off * quickness * sin;
        }
    }

    /// Some time after the last push. Nothing drives the quick vibrations then.
    fn after(&self, seconds: f64) -> Self {
        let mut later = self.clone();
        for (k, &(turn, quickness, _)) in self.turns.iter().enumerate() {
            let (sin, cos) = (quickness * seconds).sin_cos();
            let (off, speed) = (self.moved[k], self.speed[k]);
            let rings = turn.is_some();
            later.moved[k] = if rings {
                off * cos + speed / quickness * sin
            } else {
                0.0
            };
            later.speed[k] = speed * cos - off * quickness * sin;
        }
        later
    }

    /// Energy of the bent wall in J.
    fn energy(&self, modulus: f64) -> f64 {
        let squares = self.moved.iter().zip(&self.wall.squares);
        0.5 * modulus
            * squares
                .map(|(moved, square)| square * moved * moved)
                .sum::<f64>()
    }
}

/// One side of a contact that can bend: the wall, its material, and where the
/// contact pushes it for each newton.
pub(crate) type Side<'a> = (&'a Wall, Stuff, Vec<([f64; 2], Vector)>);

/// Follow a hit on walls that give way. A `mass` in kg comes closer with `speed`
/// in m/s, and the contact pushes back after `law` until `impulse` has passed or
/// the two have parted. Returns the highest force and its course.
pub(crate) fn meet(
    sides: &[Side<'_>],
    law: &Law,
    mass: f64,
    speed: f64,
    impulse: f64,
) -> Option<(f64, Course)> {
    let stiff = law.peak(0.5 * mass * speed * speed).force;
    let short = duration(stiff, impulse);
    if !(stiff > 0.0 && short.is_finite() && short > 0.0) {
        return None;
    }
    let step = short / PER_HIT;
    let mut bells: Vec<(Bell<'_>, Vec<f64>)> = Vec::new();
    // How much each newton takes off the approach in the middle of a step. The
    // quick vibrations follow at once, and the rest is halfway there.
    let mut give = 0.25 * step * step / mass;
    for (wall, stuff, spots) in sides {
        let drive = wall.drives(spots);
        let bell = Bell::new(wall, *stuff, step);
        for (&(turn, _, gives), push) in bell.turns.iter().zip(&drive) {
            give += push * push * gives * turn.map_or(1.0, |[cos, _]| 0.5 * (1.0 - cos));
        }
        bells.push((bell, drive));
    }
    let (mut close, mut speed) = (0.0, speed);
    let (mut force, mut passed) = (Vec::new(), Vec::new());
    let (mut sum, mut touched, mut time) = (0.0, 0.0, 0.0);
    while time < LONGEST * short && sum < impulse {
        // Where everything would be in the middle of this step without a force
        // in it.
        let mut approach = close + 0.5 * speed * step;
        for (bell, drive) in &bells {
            for (k, &(turn, quickness, _)) in bell.turns.iter().enumerate() {
                if let Some([cos, sin]) = turn {
                    let end = bell.moved[k] * cos + bell.speed[k] / quickness * sin;
                    approach -= 0.5 * drive[k] * (bell.moved[k] + end);
                }
            }
        }
        let now = law.force(approach, give);
        close += speed * step - 0.5 * now / mass * step * step;
        speed -= now / mass * step;
        for (bell, drive) in &mut bells {
            bell.step(&|k| drive[k] * now);
        }
        time += step;
        sum += now * step;
        force.push(now);
        passed.push((sum / impulse).min(1.0));
        if now > 0.0 {
            touched = time;
        } else if time > 1.5 * touched + 0.5 * short {
            break;
        }
    }
    let highest = force.iter().copied().fold(0.0, f64::max);
    if highest <= 0.0 {
        return None;
    }
    for value in &mut force {
        *value /= highest;
    }
    Some((
        highest,
        Course {
            step,
            force,
            passed,
        },
    ))
}

/// Largest height of a wall, compared with its radius: the functions along it
/// are too smooth for a longer one.
const LONGEST_WALL: f64 = 8.0;
/// Largest thickness compared with the outer radius for which a wall is thin.
const THICKEST: f64 = 0.25;

/// A wall as part of an object.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub form: Form,
    /// Its upper end is held and not its lower one, so it is seen upside down.
    flipped: bool,
    /// Whether a crack along and across it leaves parts that are not too small.
    pub ways: [bool; 2],
    aside: f64,
}

/// Whether a piece is round and hollow.
pub(crate) fn is_wall(shape: Shape) -> bool {
    matches!(shape, Shape::Tube { .. } | Shape::Shard { .. })
}

/// Radius of the middle of a wall.
pub(crate) fn middle(shape: Shape) -> Option<f64> {
    match shape {
        Shape::Tube { radius, wall, .. } | Shape::Shard { radius, wall, .. } => {
            Some(radius - 0.5 * wall)
        }
        _ => None,
    }
}

/// The wall of a tube or shard in an object, or why its cracks are not worked
/// out.
pub(crate) fn fit(object: &Object, part: usize, poisson: f64) -> Result<Fitted, &'static str> {
    let shape = object.parts()[part].piece.shape();
    let (radius, height, wall, arc) = match shape {
        Shape::Tube {
            radius,
            height,
            wall,
        } => (radius, height, wall, None),
        Shape::Shard {
            radius,
            height,
            wall,
            arc,
        } => (radius, height, wall, Some(arc)),
        _ => return Err("it has no wall"),
    };
    if wall > THICKEST * radius {
        return Err("thicker than a quarter of its radius");
    }
    if height > LONGEST_WALL * radius {
        return Err("longer than four times its diameter");
    }
    // Glue around a whole end, seen from the wall.
    let mut held = None;
    for layer in object.layers() {
        if !layer.pieces.contains(&part) || !is_wall(layer.piece.shape()) {
            continue;
        }
        let other = layer.pieces[usize::from(layer.pieces[0] == part)];
        if is_wall(object.parts()[other].piece.shape()) {
            return Err("glued end to end with another tube");
        }
        if held.is_some() {
            return Err("held by glue around both ends");
        }
        let place = &object.parts()[part].place;
        held = Some(place.inward(layer.place.position)[2] > 0.0);
    }
    let form = Form {
        radius: radius - 0.5 * wall,
        height,
        thickness: wall,
        arc,
        held: held.is_some(),
        poisson,
    };
    let least = 2.0 * LEAST * wall;
    let ways = [
        arc.is_none() || form.girth() >= least,
        // Along its axis, a long tube is judged as a bar.
        bar_axes(shape).is_empty() && height >= least,
    ];
    if ways == [false; 2] {
        return Err("too small to crack again");
    }
    Ok(Fitted {
        form,
        flipped: held == Some(true),
        ways,
        aside: shape.aside(),
    })
}

/// Places on a piece, in its own coordinates, with the part of a force at each.
pub(crate) type Spots = Vec<(Vector, f64)>;

/// Turn how far each place is pressed in into its part of the force, so that the
/// force has this centre. Without one, only the depth counts.
pub(crate) fn balance(spots: &mut Spots, centre: Option<Vector>) {
    let normalize = |spots: &mut Spots| {
        let sum: f64 = spots.iter().map(|(_, part)| part).sum();
        for (_, part) in spots.iter_mut() {
            *part /= sum;
        }
    };
    normalize(spots);
    let Some(centre) = centre else {
        return;
    };
    // A pressure that changes evenly along the contact. It cannot pull, so where
    // it would, the rest has to carry more.
    for _ in 0..8 {
        let mut middle = [0.0; 3];
        for (at, part) in spots.iter() {
            middle = add(middle, scale(*at, *part));
        }
        let mut spread = [[0.0; 3]; 3];
        for (at, part) in spots.iter() {
            let away = sub(*at, middle);
            for (row, x) in spread.iter_mut().zip(away) {
                *row = add(*row, scale(away, part * x));
            }
        }
        let size = spread[0][0] + spread[1][1] + spread[2][2];
        let off = sub(centre, middle);
        if size <= 0.0 || norm(off) < 1e-6 * size.sqrt() {
            return;
        }
        // The places may all lie on a line or in a plane.
        for (k, row) in spread.iter_mut().enumerate() {
            row[k] += 1e-6 * size;
        }
        let [a, b, c] = spread;
        let volume = dot(a, cross(b, c));
        let slope = [
            dot(off, cross(b, c)) / volume,
            dot(off, cross(c, a)) / volume,
            dot(off, cross(a, b)) / volume,
        ];
        for (at, part) in spots.iter_mut() {
            *part *= (1.0 + dot(slope, sub(*at, middle))).max(0.0);
        }
        spots.retain(|(_, part)| *part > 0.0);
        normalize(spots);
    }
}

/// Places all around an end and along a wall where another surface may touch.
const RIM: usize = 32;
const LINE: usize = 8;

impl Fitted {
    /// Where a contact really passes its force on, in the coordinates of the
    /// piece, with how far each place is pressed in. The solver only knows the
    /// corners of a flat contact: `corners` are all of them, and `number` is the
    /// one looked at. `gap` is the distance of the other surface from a point,
    /// and what is closer than `depth` touches in the end.
    pub fn spread(
        &self,
        corners: &[Vector],
        number: usize,
        depth: f64,
        gap: &dyn Fn(Vector) -> f64,
    ) -> Spots {
        let own = corners[number];
        let half = self.form.half_arc();
        let (x, y) = (own[0] + self.aside, own[1]);
        let (radius, angle) = (x.hypot(y), y.atan2(x));
        let around = (0..RIM).filter_map(|k| {
            // The point itself is one of them.
            let turned = angle + TAU * k as f64 / RIM as f64;
            let turned = (turned + PI).rem_euclid(TAU) - PI;
            let there = [
                radius * turned.cos() - self.aside,
                radius * turned.sin(),
                own[2],
            ];
            (turned.abs() <= half + 1e-9).then_some(there)
        });
        let along = (0..LINE).map(|k| {
            let level = (k as f64 + 0.5) / LINE as f64 - 0.5;
            [own[0], own[1], level * self.form.height]
        });
        let touching = |places: Vec<Vector>| -> Spots {
            let distance = |a: Vector, b: Vector| norm(sub(a, b));
            let found = places.into_iter().filter_map(|place| {
                // Each place belongs to the nearest corner.
                let mine = distance(place, own);
                let slack = 1e-9 * self.form.radius;
                let (mut closer, mut same) = (false, 0.0);
                for corner in corners {
                    let theirs = distance(place, *corner);
                    closer |= theirs < mine - slack;
                    same += f64::from(u8::from((theirs - mine).abs() <= slack));
                }
                let share = (depth - gap(place)) / same;
                (!closer && share > 0.0).then_some((place, share))
            });
            found.collect()
        };
        let (rim, line) = (touching(around.collect()), touching(along.collect()));
        let found = if line.len() > 1 { line } else { rim };
        if found.is_empty() {
            return vec![(own, depth)];
        }
        found
    }

    /// Place on the wall below a point in the coordinates of its piece, and the
    /// parts of a force there: along the axis, around it and outwards.
    pub fn seen(&self, point: Vector, force: Vector) -> ([f64; 2], Vector) {
        let half = self.form.half_arc();
        let angle = point[1].atan2(point[0] + self.aside);
        let angle = angle.clamp(-half, half);
        let (sin, cos) = angle.sin_cos();
        let up = if self.flipped { -1.0 } else { 1.0 };
        let level = 0.5 * self.form.height;
        (
            [angle, (up * point[2]).clamp(-level, level)],
            [
                up * force[2],
                force[1] * cos - force[0] * sin,
                force[0] * cos + force[1] * sin,
            ],
        )
    }

    /// The crack that starts at this place.
    pub fn site(&self, part: usize, place: [f64; 2], lengthwise: bool) -> Site {
        if lengthwise {
            Site::Slit {
                part,
                angle: place[0],
            }
        } else {
            Site::Cut {
                part,
                axis: 2,
                at: if self.flipped { -place[1] } else { place[1] },
            }
        }
    }
}

/// The nearest angle at which a crack along a wall leaves two sound parts: it
/// runs beside what is glued onto the wall, which makes it stronger there.
pub(crate) fn clear(object: &Object, part: usize, mut angle: f64) -> f64 {
    let wall = &object.parts()[part];
    let shape = wall.piece.shape();
    let (Shape::Tube {
        radius,
        wall: thick,
        ..
    }
    | Shape::Shard {
        radius,
        wall: thick,
        ..
    }) = shape
    else {
        return angle;
    };
    let middle = radius - 0.5 * thick;
    for layer in object.layers() {
        if !layer.pieces.contains(&part) || is_wall(layer.piece.shape()) {
            continue;
        }
        let at = wall.place.inward(layer.place.position);
        let there = at[1].atan2(at[0] + shape.aside());
        let around = rotate(wall.place.orientation, [-there.sin(), there.cos(), 0.0]);
        let along = unrotate(layer.place.orientation, around);
        let wide = extent(layer.piece.shape(), along) / middle;
        let off = (angle - there + PI).rem_euclid(TAU) - PI;
        if off.abs() < wide {
            angle = there + wide.copysign(off);
        }
    }
    if let Shape::Shard { arc, .. } = shape {
        let far = (0.5 * arc - LEAST * thick / middle).max(0.0);
        angle = angle.clamp(-far, far);
    }
    angle
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::press::{Resistance, law};
    use crate::vector::Place;

    const OUTWARDS: Vector = [0.0, 0.0, 1.0];
    const ALUMINA: Stuff = Stuff {
        modulus: 370e9,
        density: 3900.0,
    };
    /// The side of a cup.
    const CUP: Form = Form {
        radius: 0.0375,
        height: 0.08,
        thickness: 0.005,
        arc: None,
        held: false,
        poisson: 0.22,
    };

    fn assert_close(got: f64, expected: f64, tolerance: f64) {
        assert!((got / expected - 1.0).abs() < tolerance, "{got} {expected}");
    }

    /// Shift at `to` for a steady force of 1 N at each place in `from`.
    fn shift(wall: &Wall, modulus: f64, from: &[[f64; 2]], to: [f64; 2]) -> f64 {
        let mut drive = vec![0.0; wall.squares.len()];
        for at in from {
            for (sum, part) in drive.iter_mut().zip(wall.drive(*at, OUTWARDS)) {
                *sum += part;
            }
        }
        let there = wall.drive(to, OUTWARDS);
        let each = drive.iter().zip(there).zip(&wall.squares);
        each.map(|((a, b), square)| a * b / square).sum::<f64>() / modulus
    }

    /// Two forces that pinch a tube with free ends: 0.1139 inches for a thick
    /// wall and 0.02439 for a thin one are the published values of a common test
    /// for shells (MacNeal and Harder; Belytschko).
    #[test]
    fn a_pinched_tube_gives_as_published() {
        for (thickness, force, published) in [(0.094, 100.0, 0.1139), (0.015_48, 0.1, 0.02439)] {
            let wall = Wall::new(Form {
                radius: 4.953,
                height: 10.35,
                thickness,
                poisson: 0.3125,
                ..CUP
            })
            .unwrap();
            let pinch = [[0.3, 0.0], [0.3 + PI, 0.0]];
            let got = force * shift(&wall, 10.5e6, &pinch, pinch[0]);
            assert_close(got, published, 0.03);
        }
    }

    /// A short tube is a ring: two opposite forces F move it by
    /// `F R³ / (E I) (π/8 - 1/π)` each and bend it with `F R / π` below them.
    /// Its slowest vibration is known too: `2.683 √(E I / (ρ A R⁴))`.
    #[test]
    fn a_short_tube_is_a_ring() {
        let form = Form {
            radius: 1.0,
            height: 0.05,
            thickness: 0.02,
            poisson: 0.0,
            ..CUP
        };
        let wall = Wall::new(form).unwrap();
        let bends = form.height * form.thickness.powi(3) / 12.0;
        let pinch = [[0.0, 0.0], [PI, 0.0]];
        assert_close(
            shift(&wall, 1.0, &pinch, pinch[0]),
            (PI / 8.0 - 1.0 / PI) / bends,
            0.01,
        );
        let area = form.height * form.thickness;
        let slowest = 2.683 * (bends / area).sqrt();
        let stuff = Stuff {
            modulus: 1.0,
            density: 1.0,
        };
        assert_close(TAU / wall.period(stuff), slowest, 5e-3);
        // A quarter turn away from the forces the moment is F R (1/2 - 1/π), with
        // the other sign.
        let there = wall.tensions([0.5 * PI, 0.0]);
        let mut moment = 0.0;
        let drives = pinch.map(|at| wall.drive(at, OUTWARDS));
        for (k, tension) in there.iter().enumerate() {
            moment += (drives[0][k] + drives[1][k]) / wall.squares[k] * tension[3];
        }
        assert_close(moment.abs() * form.height, 0.5 - 1.0 / PI, 0.015);
    }

    /// Free walls can move and turn as a whole in six ways, which take no force.
    /// Every other vibration does.
    #[test]
    fn only_moving_as_a_whole_is_free() {
        for arc in [None, Some(TAU), Some(PI), Some(0.6)] {
            let form = Form { arc, ..CUP };
            let wall = Wall::new(form).unwrap();
            let count = 3 * ALONG * form.functions_around() - 6;
            assert_eq!(wall.squares.len(), count);
            let slowest = wall.squares.iter().copied().fold(f64::INFINITY, f64::min);
            // The slit tube is by far the softest.
            assert!(slowest > 1e-2, "{arc:?} {slowest}");
        }
    }

    /// Slowest vibrations, shifts under a force of 1 N and bending moments of
    /// shards. The numbers are from a separate program with finer functions, for
    /// a force spread over a circle of 1.6 mm.
    #[test]
    fn shards_agree_with_a_finer_calculation() {
        for (arc, at, frequency, shift_there, moments) in [
            (PI, [0.0, 0.0], 2975.0, 1.012e-8, [0.301, 0.214]),
            (PI, [0.0, 0.034], 2975.0, 1.537e-8, [0.412, 0.182]),
            (0.5 * PI, [0.0, 0.0], 7005.0, 4.187e-9, [0.254, 0.222]),
        ] {
            let form = Form {
                arc: Some(arc),
                ..CUP
            };
            let wall = Wall::new(form).unwrap();
            assert_close(1.0 / wall.period(ALUMINA), frequency, 5e-3);
            assert_close(shift(&wall, 370e9, &[at], at), shift_there, 0.1);
            let more = wall.sharper(at, 0.0);
            let drive = wall.drive(at, OUTWARDS);
            let mut found = [more[3], more[4]];
            for (k, tension) in wall.tensions(at).iter().enumerate() {
                for (sum, moment) in found.iter_mut().zip(&tension[3..5]) {
                    *sum += drive[k] / wall.squares[k] * moment;
                }
            }
            for (got, expected) in found.into_iter().zip(moments) {
                assert_close(got, expected, 0.15);
            }
        }
        // A slit tube that is hit at its slit.
        let slit = Wall::new(Form {
            arc: Some(TAU),
            ..CUP
        })
        .unwrap();
        assert_close(1.0 / slit.period(ALUMINA), 709.0, 5e-3);
    }

    /// Glue around one end holds a wall there.
    #[test]
    fn a_held_end_does_not_move() {
        let held = Wall::new(Form { held: true, ..CUP }).unwrap();
        let free = Wall::new(CUP).unwrap();
        let give = |wall: &Wall, z: f64| shift(wall, 370e9, &[[1.0, z]], [1.0, z]);
        assert!(give(&held, -0.04) < 1e-2 * give(&free, -0.04));
        // The other end hardly notices the first one, but it notices.
        let ratio = give(&held, 0.04) / give(&free, 0.04);
        assert!(ratio > 0.5 && ratio < 1.0, "{ratio}");
    }

    fn ball(energy: f64) -> (Law, f64) {
        let place = Place::ORIGIN.shifted([0.0, 0.0, 0.04]);
        let resistance = Resistance {
            modulus: 100e9,
            pressure: None,
        };
        let ball = Shape::Sphere { radius: 0.04 };
        let law = law(Some((ball, &place)), None, [0.0; 3], OUTWARDS, resistance);
        let force = law.peak(energy).force;
        (law, force)
    }

    /// A wall that gives way softens a hit. Without friction the energy goes into
    /// the ball, the contact and the wall, and nowhere else.
    #[test]
    fn a_hit_on_a_wall_keeps_its_energy() {
        let (mass, speed) = (0.3, 2.0);
        let energy = 0.5 * mass * speed * speed;
        let (law, stiff) = ball(energy);
        let wall = Wall::new(CUP).unwrap();
        let at = [0.4, 0.01];
        let side = (&wall, ALUMINA, vec![(at, [0.0, 0.0, -1.0])]);
        let far = 10.0 * mass * speed;
        let (force, course) = meet(&[side], &law, mass, speed, far).unwrap();
        assert!(
            force < 0.8 * stiff && force > 0.3 * stiff,
            "{force} {stiff}"
        );
        // Follow the wall again with that force.
        let drive: Vec<f64> = wall.drive(at, [0.0, 0.0, -force]);
        let mut bell = Bell::new(&wall, ALUMINA, course.step);
        for part in &course.force {
            bell.step(&|k| drive[k] * part);
        }
        let impulse: f64 = course.force.iter().sum::<f64>() * course.step * force;
        let after = speed - impulse / mass;
        let moving: f64 = (0..wall.squares.len())
            .filter(|&k| bell.turns[k].0.is_some())
            .map(|k| 0.5 * ALUMINA.density * bell.speed[k].powi(2))
            .sum();
        let rest = 0.5 * mass * after * after + moving + bell.energy(ALUMINA.modulus);
        assert_close(rest, energy, 5e-3);
        // A very stiff wall changes nothing.
        let hard = Stuff {
            modulus: 1e18,
            ..ALUMINA
        };
        let side = (&wall, hard, vec![(at, [0.0, 0.0, -1.0])]);
        let (force, _) = meet(&[side], &law, mass, speed, far).unwrap();
        assert_close(force, stiff, 0.01);
    }

    /// Below the strength nothing happens; above it a crack needs enough energy
    /// in the wall, too.
    #[test]
    fn a_crack_needs_strength_and_energy() {
        let wall = Wall::new(CUP).unwrap();
        let hit = |force: f64, crack: Option<f64>| {
            let bounds = Bounds {
                tension: 260e6,
                bending: 380e6,
                ductile: false,
                crack,
                budget: 1.0,
                ways: [true; 2],
            };
            let push = Push {
                at: vec![[0.3, 0.036]],
                spots: vec![([0.3, 0.036], [0.0, 0.0, -force])],
                patch: 0.0,
                course: Course::wave(3e-4),
            };
            wall.judge(ALUMINA, &bounds, &[push]).unwrap()
        };
        let weak = hit(100.0, None);
        assert!(weak.crack.is_none() && weak.share < 1.0);
        let strong = hit(100.0 / weak.share * 1.01, None);
        assert_close(strong.share, 1.01, 1e-9);
        let crack = strong.crack.unwrap();
        // It starts below the hit and runs along the wall.
        assert!(crack.lengthwise && crack.energy.is_none());
        assert_eq!(crack.place, [0.3, 0.036]);
        let force = 200.0 / weak.share;
        let tough = hit(force, Some(1e6));
        assert!(tough.crack.is_none() && tough.cracked > 0.0 && tough.cracked < 1.0);
        let easy = hit(force, Some(1.0)).crack.unwrap();
        assert_close(easy.energy.unwrap(), 0.005 * 0.08, 1e-12);
        let late = hit(force, Some(tough.cracked * 0.5e6)).crack.unwrap();
        assert!(late.after > easy.after && late.passed > easy.passed);
    }

    /// The solver reports a rim that stands on the floor as a few points. The force
    /// goes to all of it, with the sum and the centre that the solver gives; a
    /// ring that leans over touches only where it is low enough.
    #[test]
    fn a_flat_contact_pushes_on_all_that_touches() {
        let fitted = Fitted {
            form: CUP,
            flipped: false,
            ways: [true; 2],
            aside: 0.0,
        };
        let corners = [0.0, 0.5, 1.0, 1.5].map(|k: f64| {
            let (sin, cos) = (k * PI).sin_cos();
            [0.04 * cos, 0.04 * sin, -0.04]
        });
        let standing = |centre: Vector, lean: f64| {
            let gap = |point: Vector| (point[2] + 0.04).abs() + lean * (0.04 - point[0]);
            let corners = &corners[..if lean > 0.0 { 1 } else { 4 }];
            let mut spots = Spots::new();
            for number in 0..corners.len() {
                spots.extend(fitted.spread(corners, number, 1e-5, &gap));
            }
            balance(&mut spots, (lean == 0.0).then_some(centre));
            assert_close(spots.iter().map(|(_, part)| part).sum(), 1.0, 1e-12);
            assert!(spots.iter().all(|(at, _)| (at[2] + 0.04).abs() < 1e-15));
            spots
        };
        let middle = |spots: &Spots| {
            let parts = spots.iter().map(|(at, part)| scale(*at, *part));
            parts.fold([0.0; 3], add)
        };
        let even = standing([0.0, 0.0, -0.04], 0.0);
        let (least, most) = even.iter().fold((1.0_f64, 0.0_f64), |(a, b), (_, part)| {
            (a.min(*part), b.max(*part))
        });
        // Places halfway between two corners are listed for both.
        assert!(even.len() == RIM + 4 && least > 0.49 / RIM as f64 && most < 1.01 / RIM as f64);
        for centre in [[0.01, 0.0, -0.04], [-0.02, 0.015, -0.04]] {
            let got = middle(&standing(centre, 0.0));
            assert!(norm(sub(got, centre)) < 1e-4, "{got:?} {centre:?}");
        }
        let leaning = standing(corners[0], 1e-3);
        assert!(leaning.len() > 3 && leaning.iter().all(|(at, _)| at[0] > 0.03));
    }
}
