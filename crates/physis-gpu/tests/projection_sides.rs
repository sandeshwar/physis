//! The device projection on every pair of sides, with bodies on walls and across
//! periodic seams, uneven cells and small, usual and large velocities.
//!
//! A projection is determined by four properties, so they are checked directly
//! and no second solver is needed: the result is free of divergence, faces of
//! walls and bodies do not move, every other face changes by `-dt ∇φ`, and `φ`
//! has no mean.

use physis_gpu::{
    Device, Grid, Grid3D, PressureProjection, PressureProjection3D, ProjectionBc, ProjectionBounds,
    ProjectionBounds3D, ProjectionConfig, ProjectionConfig3D,
};

/// Cells of a box with a body and the staggered faces around them.
struct Case {
    size: [usize; 3],
    spacing: [f64; 3],
    wrap: [bool; 3],
    solid: Vec<bool>,
}

impl Case {
    fn cell(&self, at: [usize; 3]) -> usize {
        at[0] + self.size[0] * (at[1] + self.size[1] * at[2])
    }

    fn face(&self, axis: usize, at: [usize; 3]) -> usize {
        let mut size = self.size;
        size[axis] += 1;
        at[0] + size[0] * (at[1] + size[1] * at[2])
    }

    fn faces(&self, axis: usize) -> Vec<[usize; 3]> {
        let mut size = self.size;
        size[axis] += 1;
        every(size)
    }

    /// The cells on both sides of a face that fluid can cross.
    fn open(&self, axis: usize, at: [usize; 3]) -> Option<[usize; 2]> {
        let (mut low, mut high) = (at, at);
        let last = self.size[axis];
        if at[axis] == 0 || at[axis] == last {
            if !self.wrap[axis] {
                return None;
            }
            (low[axis], high[axis]) = (last - 1, 0);
        } else {
            low[axis] -= 1;
        }
        let pair = [self.cell(low), self.cell(high)];
        (!pair.iter().any(|&cell| self.solid[cell])).then_some(pair)
    }

    /// A rough velocity on the faces that fluid can cross, the same on both
    /// ends of a periodic direction.
    fn predictor(&self, scale: f64) -> [Vec<f64>; 3] {
        std::array::from_fn(|axis| {
            let faces = self.faces(axis);
            let mut field = vec![0.0; faces.len()];
            for at in faces {
                if self.open(axis, at).is_some() {
                    let mut seed = at;
                    seed[axis] %= self.size[axis];
                    let phase = seed[0] * 7 + seed[1] * 13 + seed[2] * 29 + axis * 5;
                    field[self.face(axis, at)] = scale * (phase as f64 * 1.7).sin();
                }
            }
            field
        })
    }

    fn check(
        &self,
        before: &[Vec<f64>; 3],
        after: &[&[f64]; 3],
        phi: &[f64],
        dt: f64,
        axes: usize,
    ) {
        let speed = before.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()));
        let width = self.spacing[..axes]
            .iter()
            .copied()
            .fold(f64::MAX, f64::min);
        let label = format!("{:?} {:?} speed {speed:e}", self.size, self.wrap);
        for axis in 0..axes {
            for at in self.faces(axis) {
                let face = self.face(axis, at);
                let change = after[axis][face] - before[axis][face];
                let expected = self.open(axis, at).map_or(0.0, |[low, high]| {
                    -dt * (phi[high] - phi[low]) / self.spacing[axis]
                });
                let error = (change - expected).abs();
                assert!(
                    error < 1e-9 * speed,
                    "{label}: face {axis} {at:?} {error:e}"
                );
            }
        }
        let (mut sum, mut largest) = (0.0, 0.0_f64);
        for at in every(self.size) {
            let cell = self.cell(at);
            if self.solid[cell] {
                assert_eq!(phi[cell], 0.0, "{label}: a solid cell has a pressure");
                continue;
            }
            let mut divergence = 0.0;
            for axis in 0..axes {
                let mut high = at;
                high[axis] += 1;
                let faces = [self.face(axis, high), self.face(axis, at)];
                divergence += (after[axis][faces[0]] - after[axis][faces[1]]) / self.spacing[axis];
            }
            let error = divergence.abs() * width;
            assert!(
                error < 1e-8 * speed,
                "{label}: divergence at {at:?} {error:e}"
            );
            sum += phi[cell];
            largest = largest.max(phi[cell].abs());
        }
        assert!(largest > 0.0, "{label}: no pressure");
        assert!(
            sum.abs() < 1e-9 * largest * phi.len() as f64,
            "{label}: mean {sum:e}"
        );
    }
}

fn every(size: [usize; 3]) -> Vec<[usize; 3]> {
    (0..size.iter().product())
        .map(|i: usize| [i % size[0], i / size[0] % size[1], i / size[0] / size[1]])
        .collect()
}

/// Cells within `radius` of `centre`, measured around periodic directions.
fn ball(size: [usize; 3], wrap: [bool; 3], centre: [f64; 3], radius: f64) -> Vec<bool> {
    let square = |at: [usize; 3]| -> f64 {
        (0..3)
            .map(|axis| {
                let mut r = (at[axis] as f64 + 0.5 - centre[axis]).abs();
                if wrap[axis] {
                    r = r.min(size[axis] as f64 - r);
                }
                if size[axis] == 1 { 0.0 } else { r * r }
            })
            .sum()
    };
    every(size)
        .into_iter()
        .map(|at| square(at) < radius * radius)
        .collect()
}

fn side(wrap: bool) -> ProjectionBc {
    if wrap {
        ProjectionBc::Periodic
    } else {
        ProjectionBc::NoSlip
    }
}

const SPEEDS: [f64; 4] = [1e-18, 1e-9, 1.0, 1e5];

#[test]
fn projection_holds_on_every_pair_of_sides() {
    let device = match Device::new().and_then(|device| {
        PressureProjection::check_limits(&device)?;
        Ok(device)
    }) {
        Ok(device) => device,
        Err(error) => return eprintln!("skipping: no usable GPU adapter ({error})"),
    };
    let dt = 0.01;
    // One size coarsens twice, one once and one not at all.
    for size in [[24, 40, 1], [14, 22, 1], [17, 21, 1]] {
        for sides in 0..4 {
            let wrap = [sides & 1 != 0, sides & 2 != 0, false];
            for centre in [[8.0, 9.5, 0.0], [0.0, 9.0, 0.0], [1.0, 20.0, 0.0]] {
                let case = Case {
                    size,
                    spacing: [0.05, 0.03, 1.0],
                    wrap,
                    solid: ball(size, wrap, centre, 3.6),
                };
                let mut solver = PressureProjection::new(
                    &device,
                    Grid::new(size[0] as u32, size[1] as u32).unwrap(),
                    ProjectionConfig::new(case.spacing[0], case.spacing[1]).with_bounds(
                        ProjectionBounds {
                            left: side(wrap[0]),
                            right: side(wrap[0]),
                            bottom: side(wrap[1]),
                            top: side(wrap[1]),
                        },
                    ),
                    Some(&case.solid),
                )
                .unwrap();
                for speed in SPEEDS {
                    let before = case.predictor(speed);
                    let out = solver.project(&before[0], &before[1], dt, None).unwrap();
                    let after = [&out.velocity_x[..], &out.velocity_y, &[]];
                    case.check(&before, &after, &out.pressure, dt, 2);
                }
            }
        }
    }
}

#[test]
fn projection3d_holds_on_every_pair_of_sides() {
    let device = match Device::new().and_then(|device| {
        PressureProjection3D::check_limits(&device)?;
        Ok(device)
    }) {
        Ok(device) => device,
        Err(error) => return eprintln!("skipping: no usable GPU adapter ({error})"),
    };
    let dt = 0.01;
    for size in [[8, 12, 16], [10, 9, 11]] {
        for sides in 0..8 {
            let wrap = [sides & 1 != 0, sides & 2 != 0, sides & 4 != 0];
            for centre in [[4.0, 5.0, 6.0], [0.0, 4.5, 8.0], [8.0, 0.5, 0.5]] {
                let case = Case {
                    size,
                    spacing: [0.05, 0.03, 0.04],
                    wrap,
                    solid: ball(size, wrap, centre, 2.4),
                };
                let mut solver = PressureProjection3D::new(
                    &device,
                    Grid3D::new(size[0] as u32, size[1] as u32, size[2] as u32).unwrap(),
                    ProjectionConfig3D::new(case.spacing[0], case.spacing[1], case.spacing[2])
                        .with_bounds(ProjectionBounds3D {
                            left: side(wrap[0]),
                            right: side(wrap[0]),
                            bottom: side(wrap[1]),
                            top: side(wrap[1]),
                            back: side(wrap[2]),
                            front: side(wrap[2]),
                        }),
                    Some(&case.solid),
                )
                .unwrap();
                for speed in SPEEDS {
                    let before = case.predictor(speed);
                    let out = solver
                        .project(&before[0], &before[1], &before[2], dt, None)
                        .unwrap();
                    let after = [&out.velocity_x[..], &out.velocity_y, &out.velocity_z];
                    case.check(&before, &after, &out.pressure, dt, 3);
                }
            }
        }
    }
}
