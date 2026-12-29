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
    /// OBJ or STL in metres. Repeat each optional mesh property once per file, in order
    #[arg(long)]
    mesh: Vec<PathBuf>,
    /// Mesh mass in kg, zero for fixed (default). File origin is the centre of mass
    #[arg(long, requires = "mesh", value_name = "KG")]
    mesh_mass: Vec<f64>,
    /// World position of the mesh origin, or of its centre of mass with --auto-inertia
    #[arg(long,requires="mesh",value_name="X,Y,Z",allow_hyphen_values=true,value_parser=components::<3>)]
    mesh_position: Vec<[f64; 3]>,
    /// Initial mesh velocity in m/s (default 0,0,0)
    #[arg(long,requires="mesh",value_name="VX,VY,VZ",allow_hyphen_values=true,value_parser=components::<3>)]
    mesh_velocity: Vec<[f64; 3]>,
    /// Derive centre of mass and inertia for positive-mass closed uniform solids
    #[arg(long, requires = "mesh_mass", conflicts_with_all = ["mesh_inertia", "mesh_tensor"])]
    auto_inertia: bool,
    /// Isotropic mesh inertia in kg m². Zero locks rotation (default)
    #[arg(long, requires = "mesh", value_name = "I")]
    mesh_inertia: Vec<f64>,
    /// Symmetric body-frame inertia entries in kg m² (zero tuple for scalar or locked)
    #[arg(long,requires="mesh",value_name="XX,YY,ZZ,XY,XZ,YZ",allow_hyphen_values=true,value_parser=components::<6>)]
    mesh_tensor: Vec<[f64; 6]>,
    /// Mesh angular velocity in rad/s. Rotation requires a positive inertia
    #[arg(long,requires="mesh",value_name="WX,WY,WZ",allow_hyphen_values=true,value_parser=components::<3>)]
    mesh_spin: Vec<[f64; 3]>,
    /// Initial mesh orientation as a unit quaternion (default 1,0,0,0)
    #[arg(long,requires="mesh",value_name="W,X,Y,Z",allow_hyphen_values=true,value_parser=components::<4>)]
    mesh_orientation: Vec<[f64; 4]>,
    /// Split one unlinked mesh on impact. Body-frame plane offset in m, impulse in N s
    #[arg(long,requires="auto_inertia",value_name="ID,NX,NY,NZ,OFFSET,IMPULSE",value_parser=components::<6>)]
    fracture: Option<[f64; 6]>,
    /// Connect two body centres. IDs start at zero. Use 0 N s for an unbreakable link
    #[arg(long,value_name="ID1,ID2,LENGTH,BREAK_IMPULSE",value_parser=components::<4>)]
    link: Vec<[f64; 4]>,
    /// Guide relative travel along a world-space axis. Limits in metres include zero.
    #[arg(long,value_name="ID1,ID2,X,Y,Z,LOW,HIGH",value_parser=components::<7>)]
    slider: Vec<[f64; 7]>,
    /// Add a horizontal floor at this height in metres
    #[arg(long, allow_negative_numbers = true)]
    floor: Option<f64>,
    /// Downward acceleration in m/s²
    #[arg(long, default_value_t = 9.80665)]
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

struct Cut {
    target: usize,
    normal: [f64; 3],
    offset: f64,
    threshold: f64,
    event: Option<Separation>,
}

struct Separation {
    ids: [usize; 2],
    time: f64,
    impulse: f64,
}

impl Cut {
    fn new(world: &World, [id, x, y, z, offset, threshold]: [f64; 6]) -> Result<Self, String> {
        if id < 0. || id.fract() != 0. || id >= world.bodies().len() as f64 || threshold <= 0. {
            return Err("fracture needs a valid body ID and positive impulse".into());
        }
        let target = id as usize;
        if world.sliders().iter().any(|s| s.bodies.contains(&target)) {
            return Err("fracture target cannot have an attached slider".into());
        }
        if world.links().iter().any(|l| l.bodies.contains(&target)) {
            return Err("fracture target cannot have an attached link".into());
        }
        let normal = [x, y, z];
        // Validate the plane and solid even when the threshold is never reached.
        world.bodies()[target].fracture(normal, offset)?;
        Ok(Self {
            target,
            normal,
            offset,
            threshold,
            event: None,
        })
    }

    fn advance(&mut self, world: &mut World, dt: f64) -> Result<usize, String> {
        let before = world.bodies()[self.target].velocity;
        let step = world.step(dt)?;
        if self.event.is_none() && step.contacts > 0 {
            let body = &world.bodies()[self.target];
            // Net contact impulse over the interval. Remove the free-flight
            // contribution and suppress noise from accumulated substeps.
            let mut jump = 0_f64;
            let mut scale = 0_f64;
            for ((v, u), g) in body.velocity.into_iter().zip(before).zip(world.gravity) {
                jump = jump.hypot((v - u) - g * dt);
                scale = scale.hypot(u.abs() + v.abs() + (g * dt).abs());
            }
            let impulse = body.mass * jump;
            if !impulse.is_finite() {
                return Err("fracture impulse outside numerical range".into());
            }
            if impulse >= self.threshold && jump > 16. * f64::EPSILON * step.substeps as f64 * scale
            {
                let ids = world.fracture(self.target, self.normal, self.offset)?;
                self.event = Some(Separation {
                    ids,
                    time: world.time(),
                    impulse,
                });
            }
        }
        Ok(step.contacts)
    }
}

impl ContactOptions {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let mut world = World::new([0., 0., -self.gravity]);
        let mut add = |mut body: Body| {
            body.restitution = self.restitution;
            body.friction = self.friction;
            world.add(body);
        };
        let mut custom_mesh = false;
        for (flag, count) in [
            ("mass", self.mesh_mass.len()),
            ("position", self.mesh_position.len()),
            ("velocity", self.mesh_velocity.len()),
            ("inertia", self.mesh_inertia.len()),
            ("spin", self.mesh_spin.len()),
            ("tensor", self.mesh_tensor.len()),
            ("orientation", self.mesh_orientation.len()),
        ] {
            if count > 0 {
                custom_mesh = true;
                if count != self.mesh.len() {
                    return Err(format!("supply --mesh-{flag} once per --mesh or omit it"));
                }
            }
        }
        if self.auto_inertia && !self.mesh_mass.iter().any(|m| *m > 0.) {
            return Err("automatic inertia requires at least one positive mesh mass".into());
        }
        let demo = self.sphere.is_empty() && self.boxes.is_empty() && !custom_mesh;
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
        if let Some(z) = self.floor.or((demo && self.mesh.is_empty()).then_some(0.)) {
            add(Body::plane([0., 0., 1.], z))
        }
        for (index, path) in self.mesh.iter().enumerate() {
            let mass = self.mesh_mass.get(index).copied().unwrap_or_default();
            let inertia = self.mesh_inertia.get(index).copied().unwrap_or_default();
            let mesh = Mesh::load(path)?;
            let mut body = if self.auto_inertia && mass > 0. {
                Body::uniform_mesh(mesh, mass)?
            } else {
                Body::moving_mesh(mesh, mass)
            };
            if let Some(&position) = self.mesh_position.get(index) {
                body.position = position;
            }
            body.velocity = self.mesh_velocity.get(index).copied().unwrap_or_default();
            if let Some(q) = self.mesh_orientation.get(index) {
                body.orientation = *q;
            }
            body.mesh_inertia = (inertia != 0.).then_some(inertia);
            if let Some(&t) = self.mesh_tensor.get(index)
                && t != [0.; 6]
            {
                body.mesh_inertia_tensor = Some(physis_sim::contact::InertiaTensor::new(t)?);
            }
            body.angular_velocity = self.mesh_spin.get(index).copied().unwrap_or_default();
            add(body);
        }
        for &[a, b, length, impulse] in &self.link {
            if [a, b]
                .iter()
                .any(|&id| id.fract() != 0. || id < 0. || id >= world.bodies().len() as f64)
            {
                return Err("links need valid integer body indices".into());
            }
            world.add_link(
                a as usize,
                b as usize,
                length,
                (impulse != 0.).then_some(impulse),
            )?;
        }
        for &[a, b, x, y, z, low, high] in &self.slider {
            if [a, b]
                .iter()
                .any(|&id| id.fract() != 0. || id < 0. || id >= world.bodies().len() as f64)
            {
                return Err("sliders need valid integer body indices".into());
            }
            world.add_slider(a as usize, b as usize, [x, y, z], Some([low, high]))?;
        }
        let mut cut = self
            .fracture
            .map(|args| Cut::new(&world, args))
            .transpose()?;
        let rotating = world
            .bodies()
            .iter()
            .any(|body| body.mesh_rotation_enabled() || body.orientation != [1., 0., 0., 0.]);
        let extra = if rotating { ",qw,qx,qy,qz" } else { "" };
        let fragment_columns = if cut.is_some() {
            ",mass_kg,fragment_of,fracture_impulse_Ns"
        } else {
            ""
        };
        let mut contacts = 0;
        let mut breaks = vec![None; world.links().len()];
        out.row(format_args!(
            "time_s,id,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,wx_rad_s,wy_rad_s,wz_rad_s{extra}{fragment_columns}"
        ))?;
        for frame in 0..=self.frames {
            if frame > 0 {
                let dt = self.duration / f64::from(self.frames);
                contacts += match &mut cut {
                    Some(c) => c.advance(&mut world, dt)?,
                    None => world.step(dt)?.contacts,
                };
                // Record the first sample showing each broken rod. The
                // physical event may lie anywhere in the preceding interval.
                for (event, link) in breaks.iter_mut().zip(world.links()) {
                    if link.broken && event.is_none() {
                        *event = Some(frame);
                    }
                }
            }
            if out.enabled() {
                for (id, body) in world.bodies().iter().enumerate() {
                    let [x, y, z] = body.position;
                    let [u, v, w] = body.velocity;
                    let [a, b, c] = body.angular_velocity;
                    let mut extra = if rotating {
                        let [qw, qx, qy, qz] = body.orientation;
                        format!(",{qw},{qx},{qy},{qz}")
                    } else {
                        String::new()
                    };
                    if let Some(c) = &cut {
                        let (parent, impulse) = match &c.event {
                            Some(e) if e.ids.contains(&id) => (
                                c.target as i64,
                                if e.time == world.time() {
                                    e.impulse
                                } else {
                                    0.
                                },
                            ),
                            _ => (-1, 0.),
                        };
                        extra.push_str(&format!(",{},{parent},{impulse}", body.mass));
                    }
                    out.row(format_args!(
                        "{},{id},{x},{y},{z},{u},{v},{w},{a},{b},{c}{extra}",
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
        if let Some(c) = cut {
            match c.event {
                Some(e) => report.push_str(&format!(
                    "\nfracture | body {} -> bodies {} and {} | {:.9e} s | {:.9e} N s",
                    c.target, e.ids[0], e.ids[1], e.time, e.impulse
                )),
                None => report.push_str(&format!("\nfracture | body {} intact", c.target)),
            }
        }
        if !self.link.is_empty() {
            let broken = world.links().iter().filter(|l| l.broken).count();
            report.push_str(&format!("\n{} links | {broken} broken", self.link.len()));
            for (id, frame) in breaks.iter().enumerate() {
                if let Some(frame) = frame {
                    report.push_str(&format!("\nlink {id} broken by frame {frame}"));
                }
            }
        }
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
            if b.mesh_rotation_enabled() {
                report.push_str(&format!(
                    " | spin {:.6?} rad/s | orientation {:.6?}",
                    b.angular_velocity, b.orientation
                ));
            }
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
    #[arg(long, default_value_t = 9.80665)]
    gravity: f64,
    /// Kinematic viscosity in m²/s
    #[arg(long, default_value_t = 1e-6)]
    viscosity: f64,
    /// Surface tension in N/m
    #[arg(long, default_value_t = 0.)]
    surface_tension: f64,
    /// Ambient density for quadratic drag in kg/m³
    #[arg(long, default_value_t = 0.)]
    air_density: f64,
    /// Approximate contact angle at walls in radians
    #[arg(long,default_value_t=std::f64::consts::FRAC_PI_2)]
    contact_angle: f64,
}

impl SplashOptions {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let setup = Liquid::splash()?;
        let mut config = *setup.config();
        config.gravity[2] = -self.gravity;
        config.viscosity = self.viscosity;
        config.surface_tension = self.surface_tension;
        config.air_density = self.air_density;
        config.contact_angle = self.contact_angle;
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
