//! Drag of the air on a solid that flies freely.

use std::f64::consts::PI;

use crate::{Object, Shape};

/// The material that the air consists of.
pub(crate) const AIR: &str = "dry_air";
/// Above this Reynolds number the drag of a smooth ball can suddenly drop to a
/// fraction, which the formula below does not know.
pub(crate) const HIGHEST_REYNOLDS: f64 = 2e5;

/// Air as a moving object feels it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flow {
    /// In kg/m³.
    pub density: f64,
    /// In Pa s.
    pub viscosity: f64,
}

/// What the drag of an object depends on besides its speed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drag {
    flow: Flow,
    /// Diameter in m of the ball with the same volume.
    diameter: f64,
    /// Surface of that ball divided by the surface of the object.
    sphericity: f64,
    mass: f64,
}

impl Drag {
    /// `None` for objects of several pieces and for hollow ones, which the
    /// formula was not made for.
    pub fn new(object: &Object, flow: Flow) -> Option<Self> {
        let [part] = object.parts() else { return None };
        let shape = part.piece.shape();
        if !matches!(
            shape,
            Shape::Sphere { .. } | Shape::Box { .. } | Shape::Cylinder { .. }
        ) {
            return None;
        }
        let diameter = (6.0 * shape.volume() / PI).cbrt();
        Some(Self {
            flow,
            diameter,
            sphericity: PI * diameter * diameter / shape.surface_area(),
            mass: object.mass(),
        })
    }

    pub fn reynolds(&self, speed: f64) -> f64 {
        self.flow.density * speed * self.diameter / self.flow.viscosity
    }

    /// Part of its speed that the object loses per second.
    fn rate(&self, speed: f64) -> f64 {
        let Flow { density, viscosity } = self.flow;
        // Written without a division by the speed, which may be zero.
        let [slow, fast] = coefficient(self.sphericity, self.reynolds(speed));
        let area = 0.25 * PI * self.diameter * self.diameter;
        0.5 * area * (slow * viscosity / self.diameter + fast * density * speed) / self.mass
    }

    /// Part of its speed that is left after some time without any other force.
    pub fn slowed(&self, speed: f64, seconds: f64) -> f64 {
        let halfway = speed * (-0.5 * seconds * self.rate(speed)).exp();
        (-seconds * self.rate(halfway)).exp()
    }
}

/// Drag coefficient as `a / Re + b`, for the shadow of the ball with the same
/// volume and averaged over the ways an object can face.
///
/// A. Haider and O. Levenspiel, Powder Technology 58 (1989) 63-70.
fn coefficient(sphericity: f64, reynolds: f64) -> [f64; 2] {
    let s = sphericity;
    let a = (2.3288 - 6.4581 * s + 2.4486 * s * s).exp();
    let b = 0.0964 + 0.5565 * s;
    let c = (4.905 - 13.8944 * s + 18.4222 * s * s - 10.2599 * s.powi(3)).exp();
    let d = (1.4681 + 12.2584 * s - 20.7322 * s * s + 15.8855 * s.powi(3)).exp();
    [
        24.0 * (1.0 + a * reynolds.powf(b)),
        c * reynolds / (reynolds + d),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard drag curve of a smooth ball, as in R. Clift, J. R. Grace and
    /// M. E. Weber, Bubbles, Drops and Particles (1978), table 5.2.
    #[test]
    fn a_ball_follows_the_standard_curve() {
        for (reynolds, measured) in [
            (1.0, 27.1),
            (10.0, 4.26),
            (100.0, 1.087),
            (1e3, 0.471),
            (1e4, 0.405),
            (1e5, 0.50),
        ] {
            let [slow, fast] = coefficient(1.0, reynolds);
            let ratio = (slow / reynolds + fast) / measured;
            assert!((0.93..1.10).contains(&ratio), "{reynolds}: {ratio}");
        }
    }

    #[test]
    fn slowing_down_does_not_depend_on_the_steps() {
        let flow = Flow {
            density: 1.2,
            viscosity: 1.8e-5,
        };
        let drag = Drag {
            flow,
            diameter: 1e-3,
            sphericity: 0.8,
            mass: 5e-7,
        };
        let after = |steps: u32| {
            (0..steps).fold(5.0, |speed, _| {
                speed * drag.slowed(speed, 0.2 / f64::from(steps))
            })
        };
        let exact = after(10_000);
        assert!(exact < 2.5);
        let errors = [after(50), after(100)].map(|speed| (speed - exact).abs());
        assert!(errors[1] < 1e-4 * exact, "{errors:?}");
        // Half the step leaves a quarter of the error.
        assert!((errors[0] / errors[1] - 4.0).abs() < 0.3, "{errors:?}");
        // Nothing that stands still is moved.
        assert!((0.0 * drag.slowed(0.0, 1.0)).abs() == 0.0);
    }
}
