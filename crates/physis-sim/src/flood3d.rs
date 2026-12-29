//! Free-surface water under gravity in a three-dimensional tank.
//!
//! Equal-mass markers carry momentum. Each step scatters velocity to MAC
//! faces, applies gravity and projects out divergence in occupied cells.
//! Pressure vanishes at faces bordering air. Closed walls are impermeable
//! and free-slip. The particle velocity update blends FLIP (95%) with PIC
//! (5%) for noise control. Only the projected grid velocity moves markers.
//!
//! The liquid-air interface and terrain have whole-cell resolution. Marker
//! mass is conserved exactly, but the volume of the occupied cells can vary.
//! No air phase, viscosity, surface tension or subcell interface model.
use crate::liquid::Particle;
use physis_discir::KahanSum;
use std::array::from_fn;

// Defined standard gravity: 9.80665 m/s^2 exact by definition.
const G: f64 = 9.80665;
const RHO: f64 = 1000.;
const MAX_CELLS: usize = 2_000_000;
const MAX_MARKERS: usize = 2_000_000;

/// Initial condition at a grid cell centre. Water velocity is in m/s.
#[derive(Clone, Copy, Debug)]
pub enum Cell {
    Solid,
    Air,
    Water([f64; 3]),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub substeps: usize,
    pub pressure_iterations: usize,
    /// Largest absolute post-projection divergence across all steps, 1/s.
    pub max_divergence: f64,
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    dims: [usize; 3],
    stride: [usize; 3],
    h: f64,
}

impl Grid {
    // A one-cell solid halo lets the stencil include all six neighbours.
    fn index(self, [i, j, k]: [usize; 3]) -> usize {
        i + 1 + (j + 1) * self.stride[1] + (k + 1) * self.stride[2]
    }

    fn locate(self, p: [f64; 3]) -> [usize; 3] {
        from_fn(|d| ((p[d] / self.h) as usize).min(self.dims[d] - 1))
    }

    // The d-face stored at cell i separates i-stride[d] and i.
    fn stencil(self, p: [f64; 3], d: usize) -> [(usize, f64); 8] {
        let mut x = p.map(|x| x / self.h + 0.5);
        // A particle infinitesimally inside the far wall can round to
        // the wall during normalization. Keep both face indices in bounds.
        x[d] = (x[d] + 0.5).min((self.dims[d] as f64 + 1.).next_down());
        let base = x[0] as usize + x[1] as usize * self.stride[1] + x[2] as usize * self.stride[2];
        let [u, v, w] = x.map(f64::fract);
        let [_, y, z] = self.stride;
        [
            (base, (1. - u) * (1. - v) * (1. - w)),
            (base + 1, u * (1. - v) * (1. - w)),
            (base + y, (1. - u) * v * (1. - w)),
            (base + y + 1, u * v * (1. - w)),
            (base + z, (1. - u) * (1. - v) * w),
            (base + z + 1, u * (1. - v) * w),
            (base + y + z, (1. - u) * v * w),
            (base + y + z + 1, u * v * w),
        ]
    }

    // The CFL check guarantees at most one crossing per coordinate.
    // Visit crossings in time order to prevent tunnelling through corners.
    fn move_marker(self, solid: &[bool], p: &mut Particle, delta: [f64; 3]) {
        let mut cell = self.locate(p.position);
        let mut contacts = [(2., 0usize, 0.); 3];
        let mut n = 0;
        for d in 0..3 {
            let boundary = (cell[d] + usize::from(delta[d] > 0.)) as f64 * self.h;
            if delta[d] != 0. {
                let t = (boundary - p.position[d]) / delta[d];
                if t <= 1. {
                    contacts[n] = (t, d, boundary);
                    n += 1;
                }
            }
            p.position[d] += delta[d];
        }
        contacts[..n].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, d, boundary) in &contacts[..n] {
            let i = self.index(cell);
            let forward = delta[d] > 0.;
            let next = if forward {
                i + self.stride[d]
            } else {
                i - self.stride[d]
            };
            if solid[next] {
                p.position[d] = boundary - delta[d].signum() * self.h * 1e-7;
                p.velocity[d] = 0.;
            } else if forward {
                cell[d] += 1;
            } else {
                cell[d] -= 1;
            }
        }
    }
}

/// Water in a rectangular tank with fixed solid obstacles. The origin
/// is the low corner, with z pointing up and lengths in metres.
#[derive(Clone, Debug)]
pub struct Tank {
    grid: Grid,
    solid: Vec<bool>,
    markers: Vec<Particle>,
    pressure: Vec<f64>,
    time: f64,
}

impl Tank {
    /// Fill a cubic grid with eight equal-mass markers per occupied cell.
    pub fn from_fn(
        dims: [usize; 3],
        spacing: f64,
        mut init: impl FnMut([f64; 3]) -> Cell,
    ) -> Result<Self, String> {
        let [nx, ny, nz] = dims;
        if dims.iter().any(|&n| !(1..=MAX_CELLS).contains(&n))
            || !(spacing > 0.
                && spacing.powi(3).is_normal()
                && (spacing.powi(3) * MAX_MARKERS as f64 * RHO).is_finite())
        {
            return Err("invalid 3D tank dimensions or spacing".into());
        }
        let count = (nx + 2)
            .checked_mul(ny + 2)
            .and_then(|n| n.checked_mul(nz + 2))
            .filter(|&n| n <= MAX_CELLS)
            .ok_or("3D tank exceeds 2000000 cells including halo")?;
        let grid = Grid {
            dims,
            stride: [1, nx + 2, (nx + 2) * (ny + 2)],
            h: spacing,
        };
        let mut solid = vec![true; count];
        let mut markers = Vec::new();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = [i, j, k];
                    let centre = idx.map(|x| (x as f64 + 0.5) * spacing);
                    let cell = init(centre);
                    solid[grid.index(idx)] = matches!(cell, Cell::Solid);
                    if let Cell::Water(velocity) = cell {
                        if velocity.iter().any(|v| !v.is_finite()) {
                            return Err("non-finite initial 3D water velocity".into());
                        }
                        if markers.len() + 8 > MAX_MARKERS {
                            return Err("3D tank exceeds 2000000 water markers".into());
                        }
                        for m in 0..8 {
                            let position = from_fn(|d| {
                                centre[d]
                                    + if m & (1 << d) == 0 {
                                        -0.25 * spacing
                                    } else {
                                        0.25 * spacing
                                    }
                            });
                            markers.push(Particle { position, velocity });
                        }
                    }
                }
            }
        }
        if markers.is_empty() {
            return Err("no 3D water cells resolved; increase grid or reservoir depth".into());
        }
        Ok(Self {
            grid,
            solid,
            markers,
            pressure: vec![0.; count],
            time: 0.,
        })
    }

    /// Markers have persistent identities in slice order.
    pub fn particles(&self) -> &[Particle] {
        &self.markers
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    /// Total water mass (kg). Each particle carries one eighth cell.
    pub fn mass(&self) -> f64 {
        self.grid.h.powi(3) * RHO * self.markers.len() as f64 / 8.
    }
    /// Last projection's cell-centred gauge pressure (Pa), before marker
    /// advection. Zero in air, solids and before the first projection.
    pub fn pressure(&self, cell: [usize; 3]) -> Option<f64> {
        (0..3)
            .all(|d| cell[d] < self.grid.dims[d])
            .then(|| self.pressure[self.grid.index(cell)])
    }

    /// Advance by a duration (seconds). Failures leave the tank unchanged.
    pub fn step(&mut self, duration: f64) -> Result<Report, String> {
        let end = self.time + duration;
        let h = self.grid.h;
        let gravity_speed = (G * h).sqrt();
        if !end.is_finite() || end <= self.time || duration * gravity_speed / h > 3500. {
            return Err("invalid or excessive 3D water duration".into());
        }
        let mut work = Work::new(self.grid, &self.solid);
        let mut markers = self.markers.clone();
        let mut elapsed = KahanSum::new();
        let mut report = Report::default();
        while elapsed.value() < duration {
            if report.substeps >= 10_000 {
                return Err("3D water step budget exhausted".into());
            }
            let max_speed = markers
                .iter()
                .flat_map(|m| m.velocity)
                .map(f64::abs)
                .fold(0., f64::max);
            let remaining = duration - elapsed.value();
            let mut dt = remaining.min(0.35 * h / (max_speed + gravity_speed));
            // A rounding-sized extra projection would apply PIC damping
            // again and divide the pressure impulse by a tiny time span.
            if remaining - dt <= 8. * f64::EPSILON * duration {
                dt = remaining;
            }
            let mut retries = 0;
            loop {
                if elapsed.value() + dt <= elapsed.value() || !(h * RHO / dt).is_finite() {
                    return Err("unresolvable 3D water timestep".into());
                }
                work.transfer(&markers, dt)?;
                report.pressure_iterations += work.project()?;
                let (max_velocity, divergence) = work.correct()?;
                if max_velocity * dt <= 0.5 * h {
                    report.max_divergence = report.max_divergence.max(divergence);
                    break;
                }
                if retries >= 16 {
                    return Err("cannot resolve projected 3D water velocity".into());
                }
                dt *= 0.5;
                retries += 1;
            }
            work.advect(&mut markers, dt)?;
            for &i in &work.wet {
                work.q[i] *= RHO * h / dt;
                if !work.q[i].is_finite() {
                    return Err("non-finite 3D water pressure".into());
                }
            }
            report.substeps += 1;
            if dt == remaining {
                break;
            }
            elapsed.add(dt);
        }
        self.pressure = work.q;
        self.markers = markers;
        self.time = end;
        Ok(report)
    }
}

#[derive(Clone, Copy, Default)]
struct Face {
    old: f64,
    velocity: f64,
    weight: f64,
    active: bool,
}

struct Work<'a> {
    grid: Grid,
    solid: &'a [bool],
    wet: Vec<usize>,
    filled: Vec<bool>,
    faces: Vec<[Face; 3]>,
    // q = pressure * dt / (density * spacing)
    q: Vec<f64>,
    diagonal: Vec<f64>,
    residual: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
}

impl<'a> Work<'a> {
    fn new(grid: Grid, solid: &'a [bool]) -> Self {
        let n = solid.len();
        Self {
            grid,
            solid,
            wet: Vec::new(),
            filled: vec![false; n],
            faces: vec![[Face::default(); 3]; n],
            q: vec![0.; n],
            diagonal: vec![0.; n],
            residual: vec![0.; n],
            direction: vec![0.; n],
            product: vec![0.; n],
        }
    }

    fn transfer(&mut self, markers: &[Particle], dt: f64) -> Result<(), String> {
        self.faces.fill([Face::default(); 3]);
        self.filled.fill(false);
        self.q.fill(0.);
        self.direction.fill(0.);
        self.wet.clear();
        for p in markers {
            let i = self.grid.index(self.grid.locate(p.position));
            if !self.filled[i] {
                self.filled[i] = true;
                self.wet.push(i);
            }
            for d in 0..3 {
                for (f, w) in self.grid.stencil(p.position, d) {
                    let face = &mut self.faces[f][d];
                    face.old += w * p.velocity[d];
                    face.weight += w;
                }
            }
        }
        for &i in &self.wet {
            let mut diagonal = 0.;
            let mut rhs = 0.;
            for (d, s) in self.grid.stride.into_iter().enumerate() {
                for (j, f, sign) in [(i - s, i, 1.), (i + s, i + s, -1.)] {
                    let face = &mut self.faces[f][d];
                    if !face.active {
                        face.active = true;
                        if face.weight > 0. {
                            face.old /= face.weight;
                        }
                        if !self.solid[j] {
                            face.velocity = face.old - if d == 2 { G * dt } else { 0. };
                        }
                    }
                    if !self.solid[j] {
                        diagonal += if self.filled[j] { 1. } else { 2. };
                    }
                    rhs += sign * face.velocity;
                }
            }
            if !rhs.is_finite() {
                return Err("invalid 3D water momentum".into());
            }
            self.residual[i] = rhs;
            // An isolated fluid cell bounded entirely by walls has zero
            // divergence and an arbitrary constant pressure.
            self.diagonal[i] = f64::max(1., diagonal);
        }
        Ok(())
    }

    // Jacobi-preconditioned conjugate gradients on the pressure Poisson
    // system. Air pressure is prescribed half a cell from the wet centre.
    // Dry direction entries stay zero, so only six indexed loads are needed.
    fn project(&mut self) -> Result<usize, String> {
        let mut rz = 0.;
        let mut max_rhs: f64 = 0.;
        for &i in &self.wet {
            self.direction[i] = self.residual[i] / self.diagonal[i];
            rz += self.residual[i] * self.direction[i];
            max_rhs = max_rhs.max(self.residual[i].abs());
        }
        if max_rhs == 0. {
            return Ok(0);
        }
        let tol = 1e-10 * max_rhs;
        for iteration in 1..=2000 {
            let mut denom = KahanSum::new();
            for &i in &self.wet {
                let mut a = self.diagonal[i] * self.direction[i];
                for s in self.grid.stride {
                    a -= self.direction[i - s] + self.direction[i + s];
                }
                self.product[i] = a;
                denom.add(a * self.direction[i]);
            }
            if !(denom.value() > 0. && denom.value().is_finite() && rz.is_finite()) {
                return Err("3D pressure system breakdown".into());
            }
            let alpha = rz / denom.value();
            let mut next = 0.;
            let mut norm: f64 = 0.;
            for &i in &self.wet {
                self.q[i] += alpha * self.direction[i];
                self.residual[i] -= alpha * self.product[i];
                norm = norm.max(self.residual[i].abs());
                next += self.residual[i] * self.residual[i] / self.diagonal[i];
            }
            if norm <= tol {
                return Ok(iteration);
            }
            let beta = next / rz;
            for &i in &self.wet {
                self.direction[i] = self.residual[i] / self.diagonal[i] + beta * self.direction[i];
            }
            rz = next;
        }
        Err("3D water pressure did not converge".into())
    }

    fn correct(&mut self) -> Result<(f64, f64), String> {
        let mut max_velocity: f64 = 0.;
        for &i in &self.wet {
            for (d, s) in self.grid.stride.into_iter().enumerate() {
                for (j, f, sign) in [(i - s, i, -1.), (i + s, i + s, 1.)] {
                    // Correct each wet/wet face once from its right cell.
                    if self.solid[j] || (j > i && self.filled[j]) {
                        continue;
                    }
                    let scale = if self.filled[j] { 1. } else { 2. };
                    let v = &mut self.faces[f][d].velocity;
                    *v += sign * scale * (self.q[i] - self.q[j]);
                    if !v.is_finite() {
                        return Err("invalid 3D projected velocity".into());
                    }
                    max_velocity = max_velocity.max(v.abs());
                }
            }
        }
        let mut divergence: f64 = 0.;
        for &i in &self.wet {
            let mut flux = 0.;
            for (d, s) in self.grid.stride.into_iter().enumerate() {
                flux += self.faces[i + s][d].velocity - self.faces[i][d].velocity;
            }
            divergence = divergence.max(flux.abs());
        }
        let rate = divergence / self.grid.h;
        if !rate.is_finite() {
            return Err("non-finite 3D velocity divergence".into());
        }
        Ok((max_velocity, rate))
    }

    fn advect(&self, markers: &mut [Particle], dt: f64) -> Result<(), String> {
        for p in markers {
            let mut delta = [0.; 3];
            for (d, x) in delta.iter_mut().enumerate() {
                let mut weight = 0.;
                let mut pic = 0.;
                let mut old = 0.;
                // Renormalize at air and tangential solid boundaries.
                for (f, w) in self.grid.stencil(p.position, d) {
                    let face = &self.faces[f][d];
                    if face.active {
                        pic += w * face.velocity;
                        old += w * face.old;
                        weight += w;
                    }
                }
                pic /= weight;
                p.velocity[d] = pic + 0.95 * (p.velocity[d] - old / weight);
                *x = dt * pic;
                if !p.velocity[d].is_finite() || !x.is_finite() {
                    return Err("invalid 3D water marker update".into());
                }
            }
            self.grid.move_marker(self.solid, p, delta);
            if self.solid[self.grid.index(self.grid.locate(p.position))] {
                return Err("3D water marker entered a solid".into());
            }
        }
        Ok(())
    }
}
