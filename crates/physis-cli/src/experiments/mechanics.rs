use super::Recorder;
use clap::Args;
use physis_discir::Grid3D;
use physis_sim::contact::{Body, World};
use physis_sim::geometry::Mesh;
use physis_sim::liquid::Liquid;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub(super) struct MeshOptions {
    /// OBJ or STL in metres
    file: PathBuf,
    /// Rasterize the closed solid into this many cells per axis inside its bounds
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=256))]
    grid: Option<u32>,
    /// Multiply all coordinates by this factor (e.g. 0.001 for millimetres)
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
}

impl MeshOptions {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let s = self.scale;
        if !s.is_finite() || s <= 0. {
            return Err("scale must be positive and finite".into());
        }
        let mut mesh = Mesh::load(&self.file)?;
        if s != 1. {
            mesh = mesh.transformed([[s, 0., 0.], [0., s, 0.], [0., 0., s]], [0.; 3])?
        }
        let (lo, hi) = mesh.bounds();
        let topology = match mesh.validate_solid() {
            Ok(()) => "closed".into(),
            Err(e) => format!("surface only ({e})"),
        };
        let mut summary = format!(
            "mesh | {} vertices | {} triangles | {topology}\nbounds {lo:?} to {hi:?} m",
            mesh.vertices().len(),
            mesh.triangles().len()
        );
        if let Some(n) = self.grid {
            mesh.validate_solid()?;
            let n = n as usize;
            let grid = Grid3D::new(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], n, n, n)
                .map_err(|e| e.to_string())?;
            let region = mesh.rasterize(&grid)?;
            summary.push_str(&format!(
                "\n{} occupied cells | estimated volume {:.9e} m³",
                region.count(),
                region.volume(&grid)
            ));
            if out.enabled() {
                out.row(format_args!("x_m,y_m,z_m"))?;
                for (i, j, k) in region.cells() {
                    let [x, y, z] = grid.cell_center(i, j, k);
                    out.row(format_args!("{x},{y},{z}"))?;
                }
            }
        } else if out.enabled() {
            out.row(format_args!("triangle,corner,x_m,y_m,z_m"))?;
            for (t, face) in mesh.triangles().iter().enumerate() {
                for (corner, &i) in face.iter().enumerate() {
                    let [x, y, z] = mesh.vertices()[i];
                    out.row(format_args!("{t},{corner},{x},{y},{z}"))?;
                }
            }
        }
        Ok(summary)
    }
}

pub(super) fn components<const N: usize>(text: &str) -> Result<[f64; N], String> {
    let values = text
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("expected a finite number, got {s:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    values
        .try_into()
        .map_err(|_| format!("expected {N} comma-separated components"))
}

#[derive(Debug, Args)]
pub(super) struct ContactOptions {
    /// Repeat to place spheres. Coordinates in metres, mass in kg, velocities in m/s
    #[arg(long,value_name="X,Y,Z,R,M,VX,VY,VZ",value_parser=components::<8>)]
    sphere: Vec<[f64; 8]>,
    /// Axis-aligned box with half extents HX,HY,HZ. Zero mass means fixed
    #[arg(long="box",value_name="X,Y,Z,HX,HY,HZ,M,VX,VY,VZ",value_parser=components::<10>)]
    boxes: Vec<[f64; 10]>,
    /// Fixed OBJ or STL surface for sphere contact, in metres
    #[arg(long)]
    mesh: Option<PathBuf>,
    /// Add a horizontal floor at this height in metres
    #[arg(long, allow_negative_numbers = true)]
    floor: Option<f64>,
    /// Downward acceleration in m/s²
    #[arg(long, default_value_t = 9.81)]
    gravity: f64,
    /// Normal speed fraction retained on impact
    #[arg(long, default_value_t = 0.8)]
    restitution: f64,
    /// Coulomb friction coefficient
    #[arg(long, default_value_t = 0.3)]
    friction: f64,
    /// Simulated seconds
    #[arg(long, default_value_t = 2.)]
    duration: f64,
    /// Output intervals. Decrease the interval for a more precise impact time
    #[arg(long,default_value_t=120,value_parser=clap::value_parser!(u32).range(1..=100000))]
    frames: u32,
}

impl ContactOptions {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let mut world = World::new([0., 0., -self.gravity]);
        let mut add = |mut body: Body| {
            body.restitution = self.restitution;
            body.friction = self.friction;
            world.add(body);
        };
        let demo = self.sphere.is_empty() && self.boxes.is_empty();
        if demo {
            for (x, u) in [(-0.75, 1.5), (0.75, -1.5)] {
                let mut body = Body::sphere([x, 0., 1.], 0.2, 1.);
                body.velocity = [u, 0., 0.];
                add(body);
            }
        }
        for &[x, y, z, r, m, u, v, w] in &self.sphere {
            let mut body = Body::sphere([x, y, z], r, m);
            body.velocity = [u, v, w];
            add(body);
        }
        for &[x, y, z, a, b, c, m, u, v, w] in &self.boxes {
            let mut body = Body::cuboid([x, y, z], [a, b, c], m);
            body.velocity = [u, v, w];
            add(body);
        }
        if let Some(z) = self.floor.or((demo && self.mesh.is_none()).then_some(0.)) {
            add(Body::plane([0., 0., 1.], z))
        }
        if let Some(path) = &self.mesh {
            add(Body::mesh(Mesh::load(path)?))
        }
        let mut contacts = 0;
        out.row(format_args!(
            "time_s,id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,wx_rad_s,wy_rad_s,wz_rad_s"
        ))?;
        for frame in 0..=self.frames {
            if frame > 0 {
                contacts += world.step(self.duration / f64::from(self.frames))?.contacts
            }
            if out.enabled() {
                for (id, body) in world.bodies().iter().enumerate() {
                    let [x, y, z] = body.position;
                    let [u, v, w] = body.velocity;
                    let [a, b, c] = body.angular_velocity;
                    out.row(format_args!(
                        "{},{id},{x},{y},{z},{u},{v},{w},{a},{b},{c}",
                        world.time()
                    ))?;
                }
            }
        }
        let mut report = format!(
            "collide | {} bodies including obstacles | {contacts} contact samples | {:.6} s",
            world.bodies().len(),
            world.time()
        );
        for (i, b) in world
            .bodies()
            .iter()
            .enumerate()
            .filter(|(_, b)| b.mass > 0.)
        {
            report.push_str(&format!(
                "\nbody {i} | position {:.6?} m | velocity {:.6?} m/s",
                b.position, b.velocity
            ));
        }
        Ok(report)
    }
}

#[derive(Debug, Args)]
pub(super) struct SplashOptions {
    /// Simulated seconds
    #[arg(long, default_value_t = 0.8)]
    duration: f64,
    /// Equal output intervals
    #[arg(long,default_value_t=48,value_parser=clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
    /// Downward acceleration in m/s²
    #[arg(long, default_value_t = 9.81)]
    gravity: f64,
    /// Kinematic viscosity in m²/s
    #[arg(long, default_value_t = 1e-6)]
    viscosity: f64,
}

impl SplashOptions {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let setup = Liquid::splash()?;
        let mut config = *setup.config();
        config.gravity[2] = -self.gravity;
        config.viscosity = self.viscosity;
        let mut liquid = Liquid::new(config, setup.particles().to_vec())?;
        out.row(format_args!("time_s,id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s"))?;
        let mut steps = 0;
        for frame in 0..=self.frames {
            if frame > 0 {
                steps += liquid.step(self.duration / f64::from(self.frames))?
            }
            if out.enabled() {
                for (i, p) in liquid.particles().iter().enumerate() {
                    let [x, y, z] = p.position;
                    let [u, v, w] = p.velocity;
                    out.row(format_args!(
                        "{},{i},{x},{y},{z},{u},{v},{w}",
                        liquid.time()
                    ))?;
                }
            }
        }
        let height = liquid
            .particles()
            .iter()
            .map(|p| p.position[2])
            .fold(0_f64, f64::max);
        Ok(format!(
            "splash | {} particles | {steps} steps | {:.6} s\nmass {:.6} kg | highest particle at end {height:.6} m",
            liquid.particles().len(),
            liquid.time(),
            liquid.mass()
        ))
    }
}
