//! A school of swimming fish in a supplied 3D current. Coordinates use
//! metres, z points up, and velocities are measured in the ground frame.
//! Water influences fish through drag, buoyancy and habitat boundaries.
//! Fish do not modify the input flow or displace water in the fluid solver.

use physis_discir::KahanSum;
use std::array::from_fn;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fish {
    pub position: [f64; 3],
    pub velocity: [f64; 3],
}

/// Use the same vertical datum for surface, bed and fish positions.
/// Columns where bed >= surface represent dry land.
#[derive(Clone, Copy, Debug)]
pub struct Habitat {
    pub bed: f64,
    pub surface: f64,
    /// Ambient flow in m/s at this point.
    pub current: [f64; 3],
}

/// Parameters shared by one school. SI units throughout.
#[derive(Clone, Copy, Debug)]
pub struct Species {
    /// Body length (m). Body diameter is 20% of length.
    pub length: f64,
    /// Bulk fish density (kg/m³).
    pub density: f64,
    pub water_density: f64,
    pub drag_coefficient: f64,
    /// Target speed relative to water (m/s). Zero disables swimming.
    pub cruise_speed: f64,
}

impl Default for Species {
    fn default() -> Self {
        Self {
            length: 0.3,
            density: 1025.,
            water_density: 1025.,
            drag_coefficient: 0.2,
            cruise_speed: 0.75,
        }
    }
}

impl Species {
    // Prolate spheroid. Projected frontal area divided by volume is
    // 3/(2 * length). Divide Archimedes' force and drag by body mass.
    fn drag(self) -> f64 {
        0.75 * self.drag_coefficient * self.water_density / (self.length * self.density)
    }
    fn buoyancy(self) -> f64 {
        9.80665 * (self.water_density / self.density - 1.)
    }
    fn radius(self) -> f64 {
        0.1 * self.length
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Report {
    pub substeps: usize,
    /// Unordered candidate pairs considered in the spatial hash.
    pub neighbor_checks: usize,
    /// Marker positions corrected for solid boundaries or surface motion.
    pub boundary_corrections: usize,
}

#[derive(Clone, Debug)]
pub struct School {
    extent: [f64; 2],
    species: Species,
    fish: Vec<Fish>,
    time: f64,
}

fn norm(x: [f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

fn direction(x: [f64; 3]) -> [f64; 3] {
    let n = norm(x);
    if n < 1e-12 {
        [1., 0., 0.]
    } else {
        x.map(|a| a / n)
    }
}

fn habitat(sample: &impl Fn([f64; 3]) -> Habitat, p: [f64; 3]) -> Result<Habitat, String> {
    let h = sample(p);
    if !h.bed.is_finite() || !h.surface.is_finite() || !norm(h.current).is_finite() {
        return Err("non-finite marine habitat".into());
    }
    Ok(h)
}

#[derive(Default, Clone, Copy)]
struct Neighbors {
    steer: [f64; 3],
    repel: [f64; 3],
    total: f64,
}

#[derive(Default)]
struct SpatialHash {
    heads: HashMap<[i64; 3], usize>,
    next: Vec<usize>,
    neighbors: Vec<Neighbors>,
}

impl SpatialHash {
    fn gather(
        &mut self,
        fish: &[Fish],
        species: Species,
        stats: &mut Report,
    ) -> Result<(), String> {
        self.heads.clear();
        self.next.clear();
        self.neighbors.resize(fish.len(), Neighbors::default());
        self.neighbors.fill(Neighbors::default());
        let reach = 5. * species.length;
        for (i, a) in fish.iter().enumerate() {
            let key = a.position.map(|x| (x / reach).floor() as i64);
            if key.iter().any(|&x| x == i64::MAX || x == i64::MIN) {
                return Err("marine position outside spatial hash range".into());
            }
            let mut checks = 0;
            // Insert only after checking all earlier fish in this
            // neighbourhood, so each pair contributes once, symmetrically.
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let bin = [key[0] + dx, key[1] + dy, key[2] + dz];
                        let Some(&first) = self.heads.get(&bin) else {
                            continue;
                        };
                        let mut j = first;
                        while j != usize::MAX {
                            checks += 1;
                            if checks > 4096 {
                                return Err("marine school locally overcrowded".into());
                            }
                            let b = fish[j];
                            let offset = from_fn(|d| b.position[d] - a.position[d]);
                            let dist = norm(offset);
                            if dist < reach {
                                let weight = 1. - dist / reach;
                                let avoid = (1. - dist / (1.5 * species.length)).max(0.);
                                let towards = direction(offset);
                                self.neighbors[i].total += weight;
                                self.neighbors[j].total += weight;
                                for d in 0..3 {
                                    let steering = weight
                                        * (0.9 * offset[d] / reach
                                            + 0.7 * (b.velocity[d] - a.velocity[d])
                                                / species.cruise_speed);
                                    let separation = 3. * avoid * towards[d];
                                    self.neighbors[i].steer[d] += steering;
                                    self.neighbors[j].steer[d] -= steering;
                                    self.neighbors[i].repel[d] -= separation;
                                    self.neighbors[j].repel[d] += separation;
                                }
                            }
                            j = self.next[j];
                        }
                    }
                }
            }
            stats.neighbor_checks += checks;
            self.next
                .push(self.heads.insert(key, i).unwrap_or(usize::MAX));
        }
        Ok(())
    }
}

impl School {
    /// Horizontal coordinates range from zero to each extent.
    pub fn new(extent: [f64; 2], fish: Vec<Fish>) -> Result<Self, String> {
        Self::with_species(extent, fish, Species::default())
    }

    pub fn with_species(
        extent: [f64; 2],
        fish: Vec<Fish>,
        species: Species,
    ) -> Result<Self, String> {
        let s = species;
        if ![s.length, s.density, s.water_density]
            .iter()
            .all(|&x| x.is_normal() && x > 0.)
            || ![s.drag_coefficient, s.cruise_speed, s.drag()]
                .iter()
                .all(|&x| x.is_finite() && x >= 0.)
            || !(5. * s.length).is_finite()
            || !(s.drag() * s.cruise_speed.powi(2)).is_finite()
            || !s.buoyancy().is_finite()
            || !extent.iter().all(|&x| x.is_finite() && x > s.length)
            || fish.is_empty()
        {
            return Err("invalid marine domain, species or empty school".into());
        }
        for f in &fish {
            if !norm(f.velocity).is_finite()
                || !f.position[2].is_finite()
                || (0..2).any(|d| !(0.0..=extent[d]).contains(&f.position[d]))
            {
                return Err("invalid fish position or velocity".into());
            }
        }
        Ok(Self {
            extent,
            fish,
            species,
            time: 0.,
        })
    }

    pub fn fish(&self) -> &[Fish] {
        &self.fish
    }
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Advance with a spatial sampler held fixed for this duration.
    /// A failed update leaves all fish and the school clock untouched.
    pub fn step(
        &mut self,
        duration: f64,
        sample: impl Fn([f64; 3]) -> Habitat,
    ) -> Result<Report, String> {
        let end = self.time + duration;
        if !end.is_finite() || end <= self.time || duration > 500. {
            return Err("invalid marine duration".into());
        }
        let mut fish = self.fish.clone();
        let mut bins = SpatialHash::default();
        let mut stats = Report::default();
        let s = self.species;
        let r = s.radius();
        let mut elapsed = KahanSum::new();
        let mut water = Vec::with_capacity(fish.len());
        while elapsed.value() < duration {
            let remaining = duration - elapsed.value();
            let mut dt = remaining.min(0.05);
            water.clear();
            for f in &mut fish {
                // Constrain the horizontal centre before sampling. A fish
                // initially flush with a wall can move into another column.
                let mut corrected = false;
                for (d, max) in self.extent.into_iter().enumerate() {
                    corrected |= clip(f, d, r, max - r);
                }
                let mut h = habitat(&sample, f.position)?;
                if h.surface - h.bed <= 2. * r {
                    return Err("fish stranded in shallow or dry habitat".into());
                }
                // A moving surface may push the fish vertically. Resample
                // shear at the corrected depth before applying drag.
                if clip(f, 2, h.bed + r, h.surface - r) {
                    h = habitat(&sample, f.position)?;
                    corrected = true;
                }
                stats.boundary_corrections += usize::from(corrected);
                let speed = norm(f.velocity).max(norm(h.current) + s.cruise_speed)
                    + (s.buoyancy().abs() * s.length).sqrt();
                if speed > 0. {
                    dt = dt.min(0.25 * s.length / speed);
                }
                water.push(h);
            }
            if remaining - dt <= 8. * f64::EPSILON * duration {
                dt = remaining;
            }
            if dt + elapsed.value() <= elapsed.value() || stats.substeps >= 10_000 {
                return Err("marine timestep budget exhausted".into());
            }
            if s.cruise_speed > 0. {
                bins.gather(&fish, s, &mut stats)?;
            }
            for (i, f) in fish.iter_mut().enumerate() {
                let h = water[i];
                let relative = from_fn(|d| f.velocity[d] - h.current[d]);
                let mut accel = [0., 0., s.buoyancy()];
                if s.cruise_speed > 0. {
                    let near = bins.neighbors[i];
                    let ahead = direction(relative);
                    let mut aim: [f64; 3] =
                        from_fn(|d| ahead[d] + near.steer[d] / near.total.max(1.) + near.repel[d]);
                    // Soft boundary avoidance over two body lengths.
                    let margin = 2. * s.length;
                    let away = |gap: f64| (1. - gap / margin).clamp(0., 1.);
                    for (d, component) in aim.iter_mut().take(2).enumerate() {
                        *component +=
                            2. * (away(f.position[d]) - away(self.extent[d] - f.position[d]));
                    }
                    aim[2] += 2. * (away(f.position[2] - h.bed) - away(h.surface - f.position[2]));
                    let mut probe = f.position;
                    for d in 0..2 {
                        probe[d] = (probe[d] + margin * ahead[d]).clamp(0., self.extent[d]);
                    }
                    let front = habitat(&sample, probe)?;
                    let depth = front.surface - front.bed;
                    if depth < s.length && depth < h.surface - h.bed {
                        aim[0] -= 2. * ahead[0] + ahead[1];
                        aim[1] -= 2. * ahead[1] - ahead[0];
                    } else if front.bed + r > probe[2] {
                        aim[2] += 1.;
                    } else if front.surface - r < probe[2] {
                        aim[2] -= 1.;
                    }
                    let goal = direction(aim);
                    let response = (s.length / s.cruise_speed).max(0.1);
                    let thrust = s.drag() * s.cruise_speed.powi(2);
                    let drive = from_fn(|d| {
                        (s.cruise_speed * goal[d] - relative[d]) / response + thrust * goal[d]
                    });
                    let cap = (2. * s.cruise_speed / response + thrust) / norm(drive);
                    for d in 0..3 {
                        accel[d] += drive[d] * cap.min(1.);
                    }
                }
                // Linearly implicit quadratic drag. The update reproduces
                // both unforced decay and constant-force terminal speed.
                let damping = 1. + dt * s.drag() * norm(relative);
                if !damping.is_finite() {
                    return Err("non-finite swimming drag".into());
                }
                let old = f.position;
                for d in 0..3 {
                    let next = h.current[d] + (relative[d] + dt * accel[d]) / damping;
                    f.position[d] += 0.5 * dt * (f.velocity[d] + next);
                    f.velocity[d] = next;
                }
                if !norm(f.velocity).is_finite() || !f.position.iter().all(|x| x.is_finite()) {
                    return Err("non-finite swimming update".into());
                }
                let mut target = f.position;
                for (x, max) in target.iter_mut().zip(self.extent) {
                    *x = x.clamp(r, max - r);
                }
                let dest = habitat(&sample, target)?;
                let depth = dest.surface - dest.bed;
                // Keep a swimming fish out of narrowing shallows before
                // it runs out of room to turn as the tide recedes.
                let shallower =
                    s.cruise_speed > 0. && depth < 0.5 * s.length && depth < h.surface - h.bed;
                if depth <= 2. * r
                    || shallower
                    || dest.bed + r > old[2] + 0.25 * s.length
                    || dest.surface - r < old[2] - 0.25 * s.length
                {
                    // A dry bank or steep terrain step blocks horizontal
                    // travel. Preserve vertical motion within the old column.
                    f.position[..2].copy_from_slice(&old[..2]);
                    f.velocity[..2].fill(0.);
                    confine(f, self.extent, h, r);
                    stats.boundary_corrections += 1;
                } else if confine(f, self.extent, dest, r) {
                    stats.boundary_corrections += 1;
                }
            }
            stats.substeps += 1;
            if dt == remaining {
                break;
            }
            elapsed.add(dt);
        }
        self.fish = fish;
        self.time = end;
        Ok(stats)
    }
}

fn clip(f: &mut Fish, d: usize, lo: f64, hi: f64) -> bool {
    if f.position[d] < lo {
        f.position[d] = lo;
        f.velocity[d] = f.velocity[d].max(0.);
        true
    } else if f.position[d] > hi {
        f.position[d] = hi;
        f.velocity[d] = f.velocity[d].min(0.);
        true
    } else {
        false
    }
}

fn confine(f: &mut Fish, extent: [f64; 2], water: Habitat, r: f64) -> bool {
    // Evaluate each axis even when the previous one needed a correction.
    let mut hit = clip(f, 0, r, extent[0] - r);
    hit |= clip(f, 1, r, extent[1] - r);
    hit |= clip(f, 2, water.bed + r, water.surface - r);
    hit
}

#[cfg(test)]
mod tests {
    use super::Species;

    #[test]
    fn buoyancy_is_archimedes_net_of_weight() {
        // a = g * (rho_water / rho_body - 1): neutral at equal densities,
        // +g when the water is twice as dense, -g/2 at half density.
        let neutral = Species {
            density: 1025.0,
            water_density: 1025.0,
            ..Default::default()
        };
        assert_eq!(neutral.buoyancy(), 0.0);
        let twice = Species {
            water_density: 2050.0,
            ..Default::default()
        };
        assert_eq!(twice.buoyancy(), 9.80665);
        let half = Species {
            water_density: 512.5,
            ..Default::default()
        };
        assert_eq!(half.buoyancy(), -9.80665 / 2.0);
    }

    #[test]
    fn drag_coefficient_recovers_the_spheroid_factor() {
        // 0.75 * Cd * rho_f / (L * rho_b) with Cd=0.2, L=0.3, rho_f=rho_b=1025
        // is exactly 0.75 * 0.2 / 0.3 = 0.5.
        let species = Species::default();
        assert!((species.drag() - 0.5).abs() < 1e-12);
    }
}
