//! Cracks that need energy to open.
//!
//! Reaching the strength only starts a crack. While it opens, it still carries
//! load, less and less in proportion to its width, until it has used up the
//! energy that its area needs (a cohesive crack after Hillerborg, with linear
//! softening). That energy comes out of the springs next to it, so it is taken
//! from the vibration and in the end from the hit.

use super::{Run, Spring, judge};
use crate::inside::{Force, Section, Site, Strain};
use crate::object::Object;
use crate::report::Failure;
use crate::solids::Strength;

/// How many times shorter the steps are than without cracks. Then the force that
/// breaks a bar is within 4 % of that with half the steps and segments of half
/// the length.
const FINER: f64 = 4.0;
/// Go on for up to this many times half a period while a crack still grows.
const LONGER: usize = 8;
/// Smallest growth that counts, as a part of a whole crack.
const GROWS: f64 = 1e-3;

/// Something that broke during a hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Broken {
    pub strain: Strain,
    /// Part of the push that had passed by then.
    pub passed: f64,
    /// When that was, in s after the start of the hit.
    pub after: f64,
    /// Energy in J that the crack used, or `None` if the material has no value
    /// and only its strength counts.
    pub energy: Option<f64>,
    /// The same with all other cracks that opened part of the way.
    pub spent: f64,
}

#[derive(Clone, Debug)]
struct Crack {
    /// Energy in J that it takes to open it all the way.
    needs: Option<f64>,
    used: f64,
    /// Load at which it started.
    start: Option<Strain>,
    /// Next to another crack, or out of energy.
    held: bool,
}

/// Energy in J that a crack through each site needs, if it is known.
fn needs(object: &Object, strength: &Strength, site: Site) -> Option<f64> {
    let (section, energy) = match site {
        Site::Layer(index) => (
            Section::of(object.layers()[index].piece.shape(), 2),
            &strength.glue_cracks[index],
        ),
        Site::Cut { part, axis, .. } => (
            Section::of(object.parts()[part].piece.shape(), axis),
            &strength.cracks[part],
        ),
        // A chain has no cracks along its pieces.
        Site::Slit { .. } => return None,
    };
    Some(energy.as_ref().ok()?.energy * section.area)
}

/// Follow a hit with cracks that open. Returns what breaks first, and for each
/// site that cracked the part of the energy that it has used. `budget` is the
/// energy in J that the hit can give.
pub(super) fn follow(
    object: &Object,
    strength: &Strength,
    forces: &[Force],
    duration: f64,
    choice: usize,
    budget: f64,
) -> (Option<Broken>, Vec<(Site, f64)>) {
    let mut run = Run::new(object, strength, forces, duration, choice, Some(FINER));
    let mut cracks: Vec<Option<Crack>> = run
        .chain
        .segments
        .iter()
        .map(|segment| {
            let (_, spring) = segment.root.as_ref()?;
            Some(Crack {
                needs: needs(object, strength, spring.site),
                used: 0.0,
                start: None,
                held: false,
            })
        })
        .collect();
    let mut broken = None;
    let mut open = |run: &mut Run| {
        broken = grow(object, strength, run, &mut cracks, budget);
        broken.is_none()
    };
    let mut goes_on = run.hit(&mut open);
    let mut before = 0.0;
    for _ in 0..LONGER {
        // `open` holds the cracks, so the shift that they leave tells whether
        // they grow.
        let now = run.lost;
        if !goes_on || now - before <= GROWS * now {
            break;
        }
        before = now;
        goes_on = run.after(0.5 * run.period, &mut open);
    }
    let parts = cracks
        .iter()
        .flatten()
        .filter_map(|crack| {
            let part = crack.used / crack.needs?;
            Some((crack.start?.site, part.min(1.0)))
        })
        .collect();
    (broken, parts)
}

/// The breaking load of a spring that comes closest to its strength.
fn load(
    object: &Object,
    strength: &Strength,
    spring: &Spring,
    tension: &[f64; 6],
) -> Option<Strain> {
    judge(object, strength, spring, tension)
        .into_iter()
        .filter(|strain| strain.failure == Failure::Breaks)
        .max_by(|a, b| a.share.total_cmp(&b.share))
}

/// Open each crack as far as the present load needs. Returns the first one that
/// gets all the way through.
fn grow(
    object: &Object,
    strength: &Strength,
    run: &mut Run,
    cracks: &mut [Option<Crack>],
    budget: f64,
) -> Option<Broken> {
    let mut over: Vec<(usize, Strain)> = Vec::new();
    for (index, crack) in cracks.iter().enumerate() {
        let (Some(crack), Some((_, spring))) = (crack, &run.chain.segments[index].root) else {
            continue;
        };
        if crack.held {
            continue;
        }
        let limit = match crack.needs {
            Some(needs) => (1.0 - crack.used / needs).max(0.0).sqrt(),
            None => 1.0,
        };
        if let Some(strain) = load(object, strength, spring, &run.tension[index])
            && strain.share > limit
        {
            over.push((index, strain));
        }
    }
    // Cracks that are already there first, and then the highest load.
    over.sort_by(|a, b| {
        let fresh = |index: usize| cracks[index].as_ref().is_some_and(|c| c.start.is_none());
        (fresh(a.0).cmp(&fresh(b.0))).then(b.1.share.total_cmp(&a.1.share))
    });
    for (index, strain) in over {
        let Some(crack) = cracks[index].as_mut().filter(|crack| !crack.held) else {
            continue;
        };
        let started = crack.start.is_some();
        let start = *crack.start.get_or_insert(strain);
        let through = |energy, spent| Broken {
            strain: start,
            passed: run.passed(),
            after: run.time,
            energy,
            spent,
        };
        let Some(needs) = crack.needs else {
            return Some(through(None, run.lost));
        };
        let stiffness = run.stiffness(index);
        let tension = run.tension[index];
        let stored = |k: usize| 0.5 * tension[k] * tension[k] / stiffness[k];
        let part = (0..6).map(stored).sum::<f64>() / needs;
        // What the crack still carries falls with the energy that it has used,
        // and that energy comes out of its own spring.
        let left = 1.0 - crack.used / needs - part;
        let keeps = if left > 0.0 {
            left / (strain.share * strain.share - part)
        } else {
            0.0
        };
        let takes = (needs * part * (1.0 - keeps)).min(needs - crack.used);
        // The force is an estimate that errs on the large side, so it can ask for
        // more than the hit has.
        if run.lost + takes > budget {
            crack.used += (budget - run.lost).max(0.0);
            for crack in cracks.iter_mut().flatten() {
                crack.held |= crack.needs.is_some();
            }
            continue;
        }
        if left <= 0.0 {
            return Some(through(Some(needs), run.lost + takes));
        }
        crack.used += takes;
        run.give(index, keeps.sqrt());
        if !started {
            shield(object, run, cracks, index);
        }
    }
    None
}

/// A crack takes the stress off the material beside it, about as far as the
/// piece is thick, so no second one starts there.
fn shield(object: &Object, run: &Run, cracks: &mut [Option<Crack>], index: usize) {
    let spring = |index: usize| {
        let segment: &super::Segment = &run.chain.segments[index];
        segment.root.as_ref().map(|(_, spring)| spring)
    };
    let Some(first) = spring(index) else {
        return;
    };
    let Site::Cut { part, axis, at } = first.site else {
        return;
    };
    let [w, h] = Section::of(object.parts()[part].piece.shape(), axis).widths;
    let reach = w.min(h).max(1.5 * first.length);
    for (other, crack) in cracks.iter_mut().enumerate().filter(|(k, _)| *k != index) {
        let near = |spring: &Spring| {
            matches!(spring.site, Site::Cut { part: p, at: a, .. }
                if p == part && (a - at).abs() < reach)
        };
        if let Some(crack) = crack
            && crack.start.is_none()
            && spring(other).is_some_and(near)
        {
            crack.held = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inside::tests::strength;
    use crate::solids::Cracking;
    use crate::swing::peaks;
    use crate::vector::Vector;
    use crate::{Glue, Joint, Library, Piece, Shape, Side, Spot};

    const WIDTH: f64 = 0.03;

    /// Two steel cubes with acrylic glue between them, which only swing on it.
    fn cubes() -> Object {
        let library = Library::builtin().unwrap();
        let cube = Shape::Box { size: [WIDTH; 3] };
        let cube = || Piece::new(cube, "structural_steel", &library).unwrap();
        let mut pair = Object::new("pair", "low", cube());
        let glue = Glue {
            material: "pmma".to_string(),
            thickness: 1e-4,
        };
        let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
        pair.glue("high", cube(), &joint, &library).unwrap();
        pair
    }

    fn bar(material: &str) -> Object {
        let size = [0.6, 0.02, 0.02];
        let library = Library::builtin().unwrap();
        let bar = Piece::new(Shape::Box { size }, material, &library).unwrap();
        Object::from(bar)
    }

    fn at(at: Vector, force: Vector) -> Force {
        Force { part: 0, at, force }
    }

    /// A blow drives the cubes apart. If it is over before the glue stretches,
    /// all depends on the energy that it gave: `m v² / 2` with the mass and the
    /// speed of one cube against the other.
    #[test]
    fn a_blow_breaks_the_glue_if_it_pays_for_the_crack() {
        let pair = cubes();
        let known = strength(&pair);
        let needs = known.glue_cracks[0].as_ref().unwrap().energy * WIDTH * WIDTH;
        let mass = pair.parts()[1].piece.mass();
        let duration = 1e-7;
        for (part, breaks) in [(0.97, false), (1.03, true)] {
            // Only the lower cube is hit, so its speed is the speed between them.
            let speed = (2.0 * part * needs / (0.5 * mass)).sqrt();
            let force = 0.5 * std::f64::consts::PI * mass * speed / duration;
            let forces = [at([0.0, 0.0, -0.5 * WIDTH], [0.0, 0.0, -force])];
            let result = peaks(&pair, &known, &forces, duration, f64::INFINITY);
            assert_eq!(result.broken.is_some(), breaks, "{part}: {result:?}");
            let glue = &result.peaks[0];
            assert!(glue.strain.share > 1.0, "{glue:?}");
            if let Some(broken) = result.broken {
                assert!((broken.energy.unwrap() / needs - 1.0).abs() < 1e-12);
                assert!((broken.strain.share - glue.strain.share).abs() < 1e-12);
            } else {
                assert!((glue.cracked - part).abs() < 0.01, "{glue:?}");
            }
        }
        // The same blow holds if the bodies cannot give that much.
        let speed = (2.0 * 1.5 * needs / (0.5 * mass)).sqrt();
        let force = 0.5 * std::f64::consts::PI * mass * speed / duration;
        let forces = [at([0.0, 0.0, -0.5 * WIDTH], [0.0, 0.0, -force])];
        assert!(
            peaks(&pair, &known, &forces, duration, 2.0 * needs)
                .broken
                .is_some()
        );
        let result = peaks(&pair, &known, &forces, duration, 0.5 * needs);
        assert!(result.broken.is_none());
        assert!((result.peaks[0].cracked - 0.5).abs() < 1e-12);
    }

    /// Work of the push = energy of motion + energy in the springs + energy of
    /// the cracks.
    #[test]
    fn no_energy_gets_lost_while_a_crack_opens() {
        let bar = bar("concrete_c30");
        let known = strength(&bar);
        let forces = [at([0.05, 0.0, -0.01], [0.0, 0.0, 900.0])];
        let mut run = Run::new(&bar, &known, &forces, 1e-3, 0, Some(FINER));
        let mut cracks: Vec<Option<Crack>> = (run.chain.segments.iter())
            .map(|segment| {
                let (_, spring) = segment.root.as_ref()?;
                Some(Crack {
                    needs: needs(&bar, &known, spring.site),
                    used: 0.0,
                    start: None,
                    held: false,
                })
            })
            .collect();
        let dot = |a: &[[f64; 6]], b: &[[f64; 6]]| -> f64 {
            let pairs = a.iter().flatten().zip(b.iter().flatten());
            pairs.map(|(a, b)| a * b).sum()
        };
        let (mut work, mut time, mut moved) = (0.0, 0.0, run.moved.clone());
        let mut broken = None;
        let level = |time: f64| {
            let turn = std::f64::consts::PI * time / 1e-3;
            if time < 1e-3 { turn.sin() } else { 0.0 }
        };
        run.hit(&mut |run| {
            let force = 0.5 * (level(time) + level(run.time));
            work += force * (dot(&run.push, &run.moved) - dot(&run.push, &moved));
            (time, moved) = (run.time, run.moved.clone());
            broken = grow(&bar, &known, run, &mut cracks, f64::INFINITY);
            broken.is_none()
        });
        let motion = 0.5 * dot(&run.speed, &run.chain.momentum(&run.speed));
        let stored: f64 = (0..run.tension.len())
            .map(|index| {
                let stiffness = run.stiffness(index);
                let tension = run.tension[index];
                (0..6)
                    .map(|k| 0.5 * tension[k] * tension[k] / stiffness[k])
                    .sum::<f64>()
            })
            .sum();
        let used: f64 = cracks.iter().flatten().map(|crack| crack.used).sum();
        assert!(used > 0.0 && (used / run.lost - 1.0).abs() < 1e-9);
        let off = work - motion - stored - used;
        assert!(off.abs() < 1e-9 * work, "{off} of {work}");
        // The spring of the crack still holds the rest of what it needs.
        let broken = broken.expect("it is hit hard enough");
        assert_eq!(broken.energy, Some(100.0 * 4e-4));
        assert!(used + stored >= 0.04, "{used} {stored}");
    }

    /// Without a value for the crack, the first place to reach its strength
    /// breaks at that moment, also when something else has a value.
    #[test]
    fn without_a_value_only_the_strength_counts() {
        let bar = bar("oak_along_grain");
        let mut known = strength(&bar);
        assert!(known.cracks[0].is_err());
        let forces = [at([0.05, 0.0, -0.01], [0.0, 0.0, 3e3])];
        let result = peaks(&bar, &known, &forces, 1e-3, f64::INFINITY);
        let (broken, peak) = (result.broken.unwrap(), result.peaks[0]);
        assert_eq!(broken.energy, None);
        assert_eq!(
            (Some(broken.passed), broken.after),
            (peak.broke_at, peak.after)
        );
        assert_eq!(broken.strain, peak.strain);
        let (alone, _) = follow(&bar, &known, &forces, 1e-3, 0, f64::INFINITY);
        let off = alone.unwrap().after / broken.after - 1.0;
        assert!(off.abs() < 0.03, "{off}");
        // The tougher it is, the later it breaks.
        let mut last = broken.after;
        for energy in [5e3, 5e4] {
            known.cracks[0] = Ok(Cracking {
                energy,
                used: Vec::new(),
            });
            let result = peaks(&bar, &known, &forces, 1e-3, f64::INFINITY);
            let after = result.broken.map_or(f64::INFINITY, |broken| broken.after);
            assert!(after > last, "{after} {last}");
            last = after;
        }
    }
}
