//! A local coastal experiment with one-way coupling between several models.
//! SI, east/north/up. The terrain and the seismic excitation are synthetic.
//! See docs/environment.md for assumptions, time scales and coordinate frames.
use crate::{
    contact::{Body, World},
    landscape::{Aircraft, Airflow, Controls, Terrain, Tree},
    marine::{Fish, Habitat, School},
    orbit::{G, System},
    seismic::{Building, Record, Storey},
    weather::{Atmosphere3D, AtmosphereConfig},
};
use std::f64::consts::TAU;

const SIDE: f64 = 1600.;
const N: usize = 10;
const DX: f64 = SIDE / N as f64;

/// Synthetic ridge and offshore shelf, 25 m vertex spacing.
pub fn ridge() -> Result<Terrain, String> {
    let heights = (0..65 * 65)
        .map(|id| {
            let x = (id % 65) as f64 * 25.;
            let y = (id / 65) as f64 * 25.;
            let hill = |x0: f64, y0: f64, width: f64| {
                (-((x - x0).powi(2) + (y - y0).powi(2)) / width.powi(2)).exp()
            };
            15. * ((x - 320.) / 100.).tanh()
                + 280. * hill(1100., 800., 265.)
                + 155. * hill(1320., 430., 250.)
        })
        .collect();
    Terrain::new([65, 65], [25.; 2], heights)
}

/// Numerical inputs to the coastal benchmark.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub wind: f64,
    pub peak_acceleration: f64,
    pub seconds: u32,
}
impl Default for Run {
    fn default() -> Self {
        Self {
            wind: 8.,
            peak_acceleration: 2.5,
            seconds: 16,
        }
    }
}
/// One simultaneous observation. Positions in the contact and structural
/// models are ground-relative. The other models use the unshaken local frame.
pub struct Snapshot<'a> {
    pub time: f64,
    pub ground: f64,
    pub solar_flux: f64,
    pub air: &'a Atmosphere3D,
    pub aircraft: &'a Aircraft,
    pub rocks: &'a [Body],
    pub trees: &'a [([f64; 3], Tree)],
    pub building: &'a Building,
    pub fish: &'a [Fish],
    pub terrain: &'a Terrain,
    pub orbits: &'a System,
}

#[derive(Debug, Default, Clone)]
pub struct Summary {
    pub gravity: f64,
    pub incident_flux: f64,
    pub contacts: usize,
    pub peak_roof_motion: f64,
    pub peak_tree_motion: f64,
    pub peak_storey_drift: f64,
    pub min_clearance: f64,
    pub relative_water_error: f64,
    pub final_cloud_kg: f64,
    pub max_rock_travel: f64,
}

fn atmosphere(wind: f64, flux: f64) -> Result<Atmosphere3D, String> {
    let mut cfg = AtmosphereConfig::new(N);
    cfg.side = SIDE;
    cfg.wind = wind;
    cfg.humidity = 1.;
    cfg.sunlight = 0.65 * flux;
    cfg.warm_rain = true;
    let mut cells = Atmosphere3D::plume_with(cfg, false)?.cells().to_vec();
    for (q, c) in cells.iter_mut().enumerate() {
        let [x, y, z] = [q % N, q / N % N, q / (N * N)].map(|v| (v as f64 + 0.5) * DX);
        c.cloud = 0.001
            * (-((x - 680.).powi(2) + (y - 800.).powi(2)) / 280_f64.powi(2)
                - (z - 760.).powi(2) / 150_f64.powi(2))
            .exp();
    }
    Atmosphere3D::new(cfg, cells)
}

// Interpolate the staggered velocity components independently. Restrict
// tangential samples to the first/last available cell centre vertically.
fn wind_at(air: &Atmosphere3D, p: [f64; 3]) -> [f64; 3] {
    let v = air.flow().velocity();
    std::array::from_fn(|d| {
        let mut x = p.map(|r| r / DX - 0.5);
        x[d] += 0.5;
        x[2] = x[2].clamp(0., (N - 1 + usize::from(d == 2)) as f64);
        let l = x.map(|a| a.floor() as isize);
        let f = x.map(|a| a - a.floor());
        let mut total = 0.;
        for mask in 0..8 {
            let mut q = l;
            let mut w = 1.;
            for a in 0..3 {
                if mask & (1 << a) != 0 {
                    q[a] += 1;
                    w *= f[a];
                } else {
                    w *= 1. - f[a];
                }
            }
            if w == 0. {
                continue;
            }
            let [i, j, k] = [
                q[0].rem_euclid(N as isize),
                q[1].rem_euclid(N as isize),
                q[2],
            ];
            total += w * match d {
                0 => v.x_at(i, j, k),
                1 => v.y_at(i, j, k),
                _ => v.z_at(i, j, k),
            };
        }
        total
    })
}

impl Run {
    /// Integrate a fresh scenario and observe at 10 Hz including t=0.
    /// Observer errors stop execution and no shared state is changed.
    pub fn simulate(
        &self,
        observe: impl FnMut(Snapshot<'_>) -> Result<(), String>,
    ) -> Result<Summary, String> {
        self.simulate_site(None, None, observe)
    }

    /// Substitute survey elevations (65 × 65 vertices at 25 m spacing,
    /// south-west first, east varying fastest) and/or a measured record.
    /// Ground acceleration is sampled at 100 Hz in this coupled scenario.
    pub fn simulate_site(
        &self,
        heights: Option<Vec<f64>>,
        motion: Option<Record>,
        mut observe: impl FnMut(Snapshot<'_>) -> Result<(), String>,
    ) -> Result<Summary, String> {
        if !(1..=20).contains(&self.seconds)
            || !(-10.0..=14.0).contains(&self.wind)
            || !(0.0..=5.0).contains(&self.peak_acceleration)
        {
            return Err(
                "coast expects 1–20 seconds, wind −10 to 14 m/s and ground acceleration 0–5 m/s²"
                    .into(),
            );
        }
        let mut solar = System::sun_earth_moon();
        let earth = &solar.bodies()[1];
        let g = G * earth.mass / earth.radius.powi(2);
        let flux = solar.flux(1)?;
        let mut air = atmosphere(self.wind, flux)?;
        let water = air.water();
        let terrain = match heights {
            None => ridge()?,
            Some(h) => {
                if h.iter().any(|&z| !(-1000.0..=1500.0).contains(&z)) {
                    return Err("terrain elevations must be in −1000 to 1500 m".into());
                }
                Terrain::new([65, 65], [25.; 2], h)?
            }
        };
        let site = |x: f64, y: f64| terrain.elevation(x, y).expect("fixed site inside terrain");
        if site(545., 650.) < 0. || site(100., 800.) >= 410. {
            return Err(
                "site needs dry land at the building and clearance at the aircraft start".into(),
            );
        }
        let quake = match motion {
            Some(record) => record,
            None => Record::ricker(0.01, 1.25, self.peak_acceleration)?,
        };
        let mut tower = Building::new(
            &[Storey {
                mass: 120000.,
                height: 3.5,
                stiffness: 170e6,
            }; 8],
            g,
            0.05,
        )?;
        tower.set_ground_acceleration(quake.acceleration(0.))?;
        let mut trees = vec![];
        for i in 0..32 {
            let x = 450. + (i % 8) as f64 * 35.;
            let y = 880. + (i / 8) as f64 * 35.;
            if site(x, y) < 0. {
                return Err("tree location is underwater".into());
            }
            trees.push((
                [x, y, site(x, y)],
                Tree::new(10., 0.15, 10e9, 400., 15., 0.12, g)?,
            ));
        }
        let mut rocks = World::new([0., 0., -g]);
        let mut slope = Body::mesh(terrain.mesh().clone());
        slope.restitution = 0.2;
        rocks.add(slope);
        let mut origins = vec![];
        for id in 0..12 {
            let x = 910. + (id % 3) as f64 * 6.;
            let y = 790. + (id / 3) as f64 * 5.;
            let start = [x, y, site(x, y) + 6. + (id % 3) as f64 * 0.4];
            let mut stone = Body::sphere(start, 2., 4. / 3. * std::f64::consts::PI * 8. * 2600.);
            stone.velocity = [-0.5 - (id % 3) as f64 * 2., (797.5 - y) * 0.4, 0.];
            stone.restitution = 0.35;
            rocks.add(stone);
            origins.push(start);
        }
        let mut plane = Aircraft {
            position: [100., 800., 410.],
            velocity: [50. + self.wind, 0., 0.],
            mass: 1100.,
            wing_area: 16.,
            zero_lift_drag: 0.03,
            induced_drag: 0.05,
            max_lift: 1.4,
        };
        let density = 1.17;
        let q = 0.5 * density * 50. * 50. * plane.wing_area;
        let cl = plane.mass * g / q;
        let control = Controls {
            thrust: q * (plane.zero_lift_drag + plane.induced_drag * cl * cl),
            lift_coefficient: cl,
            bank: 0.,
        };
        let mut school = School::new(
            [250., SIDE],
            (0..48)
                .map(|i| Fish {
                    position: [
                        120. + (i % 8) as f64 * 0.55,
                        800. + (i / 8) as f64 * 0.5,
                        -4. - (i % 3) as f64 * 0.2,
                    ],
                    velocity: [0.7, 0., 0.],
                })
                .collect(),
        )?;
        if school
            .fish()
            .iter()
            .any(|f| site(f.position[0], f.position[1]) >= f.position[2] - 0.03)
        {
            return Err("site needs open water at the initial school location".into());
        }
        let mut ground_speed = 0.;
        let mut result = Summary {
            gravity: g,
            incident_flux: flux,
            min_clearance: f64::INFINITY,
            ..Summary::default()
        };
        for frame in 0..=self.seconds * 10 {
            let time = frame as f64 / 10.;
            if frame > 0 {
                // Subcycle the building and terrain contacts at 100 Hz.
                let winds: Vec<f64> = trees
                    .iter()
                    .map(|&([x, y, z], _)| wind_at(&air, [x, y, z + 10.])[0])
                    .collect();
                for i in 0..10 {
                    let t = time - 0.1 + i as f64 * 0.01;
                    let a = quake.acceleration(t + 0.005);
                    tower.step(0.01, quake.acceleration(t + 0.01))?;
                    result.peak_roof_motion =
                        result.peak_roof_motion.max(tower.displacements()[7].abs());
                    for &drift in tower.drifts() {
                        result.peak_storey_drift = result.peak_storey_drift.max(drift.abs());
                    }
                    for ((_, tree), wind) in trees.iter_mut().zip(&winds) {
                        // Tree velocity is relative to the moving base.
                        tree.step(0.01, wind - (ground_speed + 0.005 * a), 1.2, a)?;
                        result.peak_tree_motion =
                            result.peak_tree_motion.max(tree.displacement().abs());
                    }
                    ground_speed += 0.01 * a;
                    rocks.gravity[0] = -a;
                    result.contacts += rocks
                        .step(0.01)
                        .map_err(|e| format!("rockfall at {t} s: {e}"))?
                        .contacts;
                }
                for (rock, p) in rocks.bodies()[1..].iter().zip(&origins) {
                    if terrain
                        .elevation(rock.position[0], rock.position[1])
                        .is_none()
                    {
                        return Err("boulder left terrain domain".into());
                    }
                    result.max_rock_travel = result
                        .max_rock_travel
                        .max((rock.position[0] - p[0]).hypot(rock.position[1] - p[1]));
                }
                let offshore = wind_at(&air, [120., 800., 10.])[0];
                for i in 0..2 {
                    let wind = wind_at(&air, plane.position);
                    let (_, hit) = plane.step(
                        0.05,
                        Airflow {
                            wind,
                            density,
                            gravity: g,
                        },
                        control,
                        &terrain,
                    )?;
                    if hit {
                        return Err("aircraft impacted terrain".into());
                    }
                    let t = time - 0.075 + i as f64 * 0.05;
                    school.step(0.05, |[x, y, z]| {
                        // Linear deep-water wave and a prescribed wind-driven drift.
                        let k = TAU / 12.;
                        let omega = (g * k).sqrt();
                        let phase = k * x - omega * t;
                        let speed = 0.12 * omega * (k * z).exp();
                        Habitat {
                            bed: site(x, y),
                            surface: 0.12 * phase.cos(),
                            current: [
                                0.02 * offshore * (z / 10.).exp() + speed * phase.cos(),
                                0.,
                                speed * phase.sin(),
                            ],
                        }
                    })?;
                }
                solar.step(0.1)?;
                air.step(0.1)?;
            }
            let [x, y, z] = plane.position;
            result.min_clearance = result.min_clearance.min(z - site(x, y).max(0.));
            observe(Snapshot {
                time,
                ground: quake.acceleration(time),
                solar_flux: solar.flux(1)?,
                air: &air,
                aircraft: &plane,
                rocks: &rocks.bodies()[1..],
                trees: &trees,
                building: &tower,
                fish: school.fish(),
                terrain: &terrain,
                orbits: &solar,
            })?;
        }
        result.relative_water_error = (air.water() + air.fallout() - water).abs() / water;
        result.final_cloud_kg = air.cells().iter().map(|c| c.cloud).sum::<f64>() * DX.powi(3) * 1.2;
        Ok(result)
    }
}
