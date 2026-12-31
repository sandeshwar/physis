//! Drop a hollow ceramic vase, break it when the impact impulse passes a
//! threshold and follow every shard until it comes to rest.
//!
//! ```sh
//! cargo run --release -p physis-sim --example vase_shatter -- motion.json
//! ```
//!
//! The crack pattern is an input, not a prediction: the wall is divided into
//! Voronoi cells that get smaller towards the point of impact. Everything after
//! that is computed. The shards share the mass of the vase, start with its rigid
//! velocity field and then collide with the floor and with each other through
//! [`physis_sim::contact::World`]. Shards collide as convex slabs with straight
//! sides, which fill their slight curvature, so the wavy edges that are drawn can
//! enter a neighbour by a fraction of the wall thickness. Fine chips around the
//! impact bounce on the floor only; their number and speed are chosen for looks.
//!
//! The file holds the shard surfaces and the motion for
//! `examples/simulation/vase_shatter_render.py`.
use physis_sim::{
    contact::{Body, PairMaterial, Shape, SolverSettings, World},
    geometry::Mesh,
};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Arc;

type V = [f64; 3];

const THICKNESS: f64 = 0.0046;
const DENSITY: f64 = 2350.0;
const AROUND: usize = 132;
/// Impulse the vase takes before it breaks, in N s.
const STRENGTH: f64 = 0.9;
/// Restitution and friction of glazed ceramic on a stone floor.
const BOUNCE: f64 = 0.7;
const SLIDE: f64 = 0.2;
const DROP: f64 = 1.1;
/// How far the cracks wander from straight cuts, in metres.
const WAVINESS: f64 = 0.0006;
const CHIPS: usize = 260;
const SAMPLE: f64 = 1.0 / 480.0;
/// Collision steps per sample once the vase is in pieces.
const SUBSTEPS: usize = 10;
const DURATION: f64 = 2.6;

fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, s: f64) -> V {
    a.map(|x| x * s)
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V) -> V {
    mul(a, norm(a).recip())
}
fn mix(a: V, b: V, t: f64) -> V {
    add(mul(a, 1.0 - t), mul(b, t))
}

/// Cells are measured with heights shrunk, so shards are longer along the vase
/// than around it. Their borders are still planes, with normal `stretch(b - a)`.
fn stretch(v: V) -> V {
    [v[0], v[1], 0.4 * v[2]]
}
fn far_apart(a: V, b: V) -> f64 {
    let d = sub(a, b);
    dot(d, stretch(d)).sqrt()
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.next() - 1.0
    }
}

/// A point of the middle surface with its normal and half the wall thickness.
#[derive(Clone, Copy)]
struct Point {
    at: V,
    normal: V,
    half: f64,
    /// On the rim of the vase.
    lip: bool,
}

/// Middle surface of the wall as a triangulated disc, base centre to lip.
struct Surface {
    points: Vec<Point>,
    faces: Vec<[usize; 3]>,
}

fn vase() -> Surface {
    // Radius and height along the profile, in metres.
    let knots: [[f64; 2]; 14] = [
        [0.000, 0.003],
        [0.018, 0.003],
        [0.034, 0.003],
        [0.0405, 0.0065],
        [0.049, 0.024],
        [0.066, 0.062],
        [0.0775, 0.105],
        [0.0770, 0.145],
        [0.0610, 0.185],
        [0.0405, 0.214],
        [0.0325, 0.236],
        [0.0335, 0.256],
        [0.0410, 0.274],
        [0.0490, 0.283],
    ];
    let knot = |i: isize| -> [f64; 2] {
        if i < 0 {
            [-knots[1][0], knots[1][1]]
        } else if i as usize >= knots.len() {
            let [a, b] = [knots[knots.len() - 2], knots[knots.len() - 1]];
            [2.0 * b[0] - a[0], 2.0 * b[1] - a[1]]
        } else {
            knots[i as usize]
        }
    };
    let mut fine = Vec::new();
    for i in 0..knots.len() as isize - 1 {
        let p = [knot(i - 1), knot(i), knot(i + 1), knot(i + 2)];
        for step in 0..64 {
            let t = f64::from(step) / 64.0;
            fine.push(std::array::from_fn::<f64, 2, _>(|k| {
                let [a, b, c, d] = p.map(|q| q[k]);
                0.5 * (2.0 * b
                    + t * (c - a)
                    + t * t * (2.0 * a - 5.0 * b + 4.0 * c - d)
                    + t * t * t * (3.0 * b - a - 3.0 * c + d))
            }));
        }
    }
    fine.push(knots[knots.len() - 1]);
    let mut length = vec![0.0];
    for w in fine.windows(2) {
        length.push(length[length.len() - 1] + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
    }
    let total = length[length.len() - 1];
    let sample = |s: f64| -> ([f64; 2], [f64; 2]) {
        let k = length.partition_point(|&l| l < s).clamp(1, fine.len() - 1);
        let t = (s - length[k - 1]) / (length[k] - length[k - 1]);
        let (a, b) = (fine[k - 1], fine[k]);
        let tangent = [b[0] - a[0], b[1] - a[1]];
        let size = tangent[0].hypot(tangent[1]);
        (
            [a[0] + t * tangent[0], a[1] + t * tangent[1]],
            [tangent[1] / size, -tangent[0] / size],
        )
    };
    let round = 0.5 * THICKNESS;
    let rings = ((total - round) / 0.0033) as usize;
    let mut stations: Vec<f64> = (1..=rings)
        .map(|i| (total - round) * i as f64 / rings as f64)
        .collect();
    stations.extend([0.35, 0.6, 0.8, 0.93, 0.99].map(|f| total - round + round * f));

    let mut points = vec![Point {
        at: [0.0, 0.0, knots[0][1]],
        normal: [0.0, 0.0, -1.0],
        half: round,
        lip: false,
    }];
    for (ring, &s) in stations.iter().enumerate() {
        let ([r, z], [nr, nz]) = sample(s);
        let past = ((s - (total - round)) / round).max(0.0);
        for j in 0..AROUND {
            let (sin, cos) = (std::f64::consts::TAU * j as f64 / AROUND as f64).sin_cos();
            points.push(Point {
                at: [r * cos, r * sin, z],
                normal: [nr * cos, nr * sin, nz],
                half: round * (1.0 - past * past).sqrt(),
                lip: ring + 1 == stations.len(),
            });
        }
    }
    let id = |ring: usize, j: usize| 1 + ring * AROUND + j % AROUND;
    let mut faces = Vec::new();
    for j in 0..AROUND {
        // Seen from outside: the normal of the base points down.
        faces.push([0, id(0, j + 1), id(0, j)]);
        for ring in 0..stations.len() - 1 {
            let (a, b, c, d) = (
                id(ring, j),
                id(ring, j + 1),
                id(ring + 1, j + 1),
                id(ring + 1, j),
            );
            if (ring + j) % 2 == 0 {
                faces.extend([[a, b, c], [a, c, d]]);
            } else {
                faces.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    Surface { points, faces }
}

/// Smooth displacement of a few millimetres that keeps cracks from being straight.
fn warp(p: V, amount: f64) -> V {
    let wave = |a: f64, b: f64, c: f64, phase: f64| (p[0] * a + p[1] * b + p[2] * c + phase).sin();
    add(
        p,
        mul(
            [
                wave(130.0, 210.0, -90.0, 0.4) + 0.5 * wave(-420.0, 330.0, 510.0, 1.9),
                wave(-170.0, 120.0, 200.0, 2.6) + 0.5 * wave(380.0, 470.0, -350.0, 0.7),
                wave(150.0, -140.0, 180.0, 4.4) + 0.5 * wave(500.0, -390.0, 310.0, 3.3),
            ],
            amount,
        ),
    )
}

/// The surface cut along the borders of the seeds' Voronoi cells.
struct Cut {
    points: Vec<Point>,
    /// Faces of each cell, wound like the surface.
    cells: Vec<Vec<[usize; 3]>>,
}

fn cut(surface: &Surface, seeds: &[V], amount: f64) -> Cut {
    let mut points = surface.points.clone();
    let place: Vec<V> = points.iter().map(|p| warp(p.at, amount)).collect();
    let distance = |v: usize, k: usize| far_apart(place[v], seeds[k]);
    let label: Vec<usize> = (0..place.len())
        .map(|v| {
            (0..seeds.len())
                .min_by(|&a, &b| distance(v, a).total_cmp(&distance(v, b)))
                .unwrap()
        })
        .collect();
    let mut cells = vec![Vec::new(); seeds.len()];
    let mut split = HashMap::new();
    let between = |points: &mut Vec<Point>, a: Point, b: Point, t: f64| {
        points.push(Point {
            at: mix(a.at, b.at, t),
            normal: unit(mix(a.normal, b.normal, t)),
            half: a.half + (b.half - a.half) * t,
            lip: a.lip && b.lip,
        });
        points.len() - 1
    };
    for face in &surface.faces {
        let l = face.map(|v| label[v]);
        if l[0] == l[1] && l[1] == l[2] {
            cells[l[0]].push(*face);
            continue;
        }
        // Crossing point of every edge whose ends belong to different cells.
        let crossing: [Option<usize>; 3] = std::array::from_fn(|e| {
            let (u, v) = (
                face[e].min(face[(e + 1) % 3]),
                face[e].max(face[(e + 1) % 3]),
            );
            (label[u] != label[v]).then(|| {
                *split.entry((u, v)).or_insert_with(|| {
                    let (p, q) = (label[u], label[v]);
                    let near = distance(u, q) - distance(u, p);
                    let far = distance(v, p) - distance(v, q);
                    let t = (near / (near + far)).clamp(0.12, 0.88);
                    let (a, b) = (points[u], points[v]);
                    between(&mut points, a, b, t)
                })
            })
        });
        if let [Some(a), Some(b), Some(c)] = crossing {
            let (first, second) = (points[a], points[b]);
            let middle = between(&mut points, first, second, 0.5);
            let (m, end) = (points[middle], points[c]);
            points[middle] = Point {
                at: mix(m.at, end.at, 1.0 / 3.0),
                normal: unit(mix(m.normal, end.normal, 1.0 / 3.0)),
                half: m.half + (end.half - m.half) / 3.0,
                lip: false,
            };
            for (corner, next, last) in [(0, a, c), (1, b, a), (2, c, b)] {
                cells[l[corner]]
                    .extend([[face[corner], next, middle], [face[corner], middle, last]]);
            }
        } else {
            let lone = (0..3).find(|&i| crossing[i].is_some() && crossing[(i + 2) % 3].is_some());
            let i = lone.unwrap();
            let (next, last) = (crossing[i].unwrap(), crossing[(i + 2) % 3].unwrap());
            let (b, c) = (face[(i + 1) % 3], face[(i + 2) % 3]);
            cells[l[i]].push([face[i], next, last]);
            cells[l[(i + 1) % 3]].extend([[next, b, c], [next, c, last]]);
        }
    }
    Cut { points, cells }
}

/// Closed solid between the two sides of the wall. Kind 0 is the outside, 1 the
/// inside and the lip and 2 a broken edge.
struct Solid {
    vertices: Vec<V>,
    faces: Vec<[usize; 3]>,
    kinds: Vec<u8>,
}

fn thicken(points: &[Point], faces: &[[usize; 3]]) -> Solid {
    let mut solid = Solid {
        vertices: Vec::new(),
        faces: Vec::new(),
        kinds: Vec::new(),
    };
    let mut ids: BTreeMap<(usize, u8), usize> = BTreeMap::new();
    let mut border = BTreeMap::new();
    for f in faces {
        for e in 0..3 {
            let (a, b) = (f[e], f[(e + 1) % 3]);
            if border.remove(&(b, a)).is_none() {
                border.insert((a, b), ());
            }
        }
    }
    // Layers through the wall: 0 outside, 3 inside. The layers between are
    // rough, equally for both shards that share the edge.
    let mut vertex = |v: usize, layer: u8, solid: &mut Solid| {
        *ids.entry((v, layer)).or_insert_with(|| {
            let p = points[v];
            let depth = [1.0, 0.36, -0.36, -1.0][layer as usize];
            let mut at = add(p.at, mul(p.normal, depth * p.half));
            if layer == 1 || layer == 2 {
                let mut random = Random((v * 4 + layer as usize) as u64 * 7919);
                at = add(
                    at,
                    [(); 3].map(|()| 2.6e-4 * random.signed() * p.half / (0.5 * THICKNESS)),
                );
            }
            solid.vertices.push(at);
            solid.vertices.len() - 1
        })
    };
    for f in faces {
        let outside = f.map(|v| vertex(v, 0, &mut solid));
        let inside = [f[0], f[2], f[1]].map(|v| vertex(v, 3, &mut solid));
        solid.faces.extend([outside, inside]);
        solid.kinds.extend([0, 1]);
    }
    for &(a, b) in border.keys() {
        let kind = if points[a].lip && points[b].lip { 1 } else { 2 };
        for w in 0..3 {
            let [p, q] = [a, b].map(|v| vertex(v, w, &mut solid));
            let [r, s] = [a, b].map(|v| vertex(v, w + 1, &mut solid));
            solid.faces.extend([[q, p, r], [q, r, s]]);
            solid.kinds.extend([kind, kind]);
        }
    }
    solid
}

/// Corners of the slab that stands in for a shard: well spread points of its
/// middle surface, moved to both sides of the wall. They stay on their own side
/// of the planes between `own` and the other seeds, so no two slabs overlap.
fn corners(cell: &[Point], limit: usize, own: usize, seeds: &[V], random: &mut Random) -> Vec<V> {
    let centre = mul(
        cell.iter().fold([0.0; 3], |s, p| add(s, p.at)),
        1.0 / cell.len() as f64,
    );
    let farthest = |score: &dyn Fn(V) -> f64| {
        *cell
            .iter()
            .max_by(|a, b| score(a.at).total_cmp(&score(b.at)))
            .unwrap()
    };
    let mut chosen = vec![farthest(&|p| norm(sub(p, centre)))];
    while chosen.len() < limit {
        let gap = |p: V| {
            chosen
                .iter()
                .map(|c| norm(sub(p, c.at)))
                .fold(f64::INFINITY, f64::min)
        };
        let next = farthest(&gap);
        if gap(next.at) < 1e-3 {
            break;
        }
        chosen.push(next);
    }
    let mut slab: Vec<V> = chosen
        .iter()
        .flat_map(|p| [1.0, -1.0].map(|side| add(p.at, mul(p.normal, side * p.half))))
        .collect();
    for p in &mut slab {
        *p = add(*p, [(); 3].map(|()| 5e-5 * random.signed()));
        for _ in 0..8 {
            for (k, &other) in seeds.iter().enumerate() {
                if k != own {
                    let axis = unit(stretch(sub(other, seeds[own])));
                    let over = dot(sub(*p, mix(seeds[own], other, 0.5)), axis);
                    if over > -5e-5 {
                        // Uneven gaps keep the corners of a border from
                        // lying in one plane.
                        let gap = 1e-4 + 1e-4 * random.next();
                        *p = sub(*p, mul(axis, over + gap));
                    }
                }
            }
        }
    }
    slab
}

/// Triangles of the convex hull of a few points in general position.
fn wrap(points: &[V]) -> Result<Mesh, String> {
    let n = points.len();
    let mut faces = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            for c in b + 1..n {
                let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
                let side = |k: usize| dot(normal, sub(points[k], points[a]));
                let mut rest = (0..n).filter(|&k| k != a && k != b && k != c).map(side);
                if rest.clone().all(|s| s < 0.0) {
                    faces.push([a, b, c]);
                } else if rest.all(|s| s > 0.0) {
                    faces.push([a, c, b]);
                }
            }
        }
    }
    let mut used: Vec<usize> = faces.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let faces = faces
        .iter()
        .map(|f| f.map(|v| used.binary_search(&v).unwrap()))
        .collect();
    let mesh = Mesh::new(used.iter().map(|&v| points[v]).collect(), faces)?;
    mesh.validate_solid()?;
    Ok(mesh)
}

/// Shard `k` in the frame of the vase: the body that collides, whose mass and
/// inertia are those of the real shape, and the surface to draw.
fn shard(
    shapes: &Cut,
    straight: &Cut,
    k: usize,
    seeds: &[V],
    random: &mut Random,
) -> Result<(Body, Solid), String> {
    if shapes.cells[k].is_empty() || straight.cells[k].is_empty() {
        return Err("empty cell".into());
    }
    let solid = thicken(&shapes.points, &shapes.cells[k]);
    let mesh = Mesh::new(solid.vertices.clone(), solid.faces.clone())?;
    let mass = volume(&mesh) * DENSITY;
    let mut body = Body::uniform_mesh(mesh, mass)?;
    let mut used: Vec<usize> = straight.cells[k].iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let cell: Vec<Point> = used.iter().map(|&v| straight.points[v]).collect();
    let slab = (0..20)
        .find_map(|_| {
            let corners = corners(&cell, 12, k, seeds, random);
            let corners: Vec<V> = corners.iter().map(|&p| sub(p, body.position)).collect();
            wrap(&corners).ok()
        })
        .ok_or("no slab")?;
    body.shape = Shape::Mesh(Arc::new(slab));
    Ok((body, solid))
}

fn volume(mesh: &Mesh) -> f64 {
    mesh.triangles()
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.vertices()[i]);
            dot(a, cross(b, c)) / 6.0
        })
        .sum()
}

/// Crumbs from around the point of impact, as small spheres that bounce on the
/// floor but not on the shards. Their number, size and spread are chosen for the
/// picture and their mass, below 1 g in all, is not taken from the vase.
fn chips(
    parent: &Body,
    surface: &Surface,
    centre: V,
    struck: V,
    samples: usize,
    floor: &dyn Fn() -> Body,
    random: &mut Random,
) -> Result<String, String> {
    let mut worlds = Vec::new();
    while worlds.len() < CHIPS {
        let point = surface.points[(random.next() * surface.points.len() as f64) as usize];
        let near = (-norm(sub(point.at, struck)) / 0.035).exp();
        if random.next() > near {
            continue;
        }
        let radius = 0.00035 + 0.0013 * random.next().powi(3);
        let mut position = parent.world_point(sub(point.at, centre));
        position[2] = position[2].max(1.5 * radius);
        let mass = DENSITY * 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        let mut chip = Body::sphere(position, radius, mass);
        let heading = std::f64::consts::TAU * random.next();
        let speed = 0.25 + 2.1 * random.next().powi(2);
        let rise = 0.9 * random.next().powi(2);
        chip.velocity = [
            0.4 * parent.velocity[0] + speed * heading.cos(),
            speed * heading.sin(),
            speed * rise,
        ];
        chip.restitution = 0.5;
        chip.friction = 0.4;
        chip.rolling_friction = 0.12;
        let mut world = World::new([0.0, 0.0, -9.80665]);
        world.add(floor());
        world.add(chip);
        worlds.push((radius, world));
    }
    // The chips never touch each other, so they can be followed in parallel.
    let follow = |(radius, world): &mut (f64, World)| -> Result<String, String> {
        let mut out = format!("{{\"radius\":{radius:.6},\"path\":[");
        for i in 0..samples {
            let [x, y, z] = world.bodies()[1].position;
            let sep = if i > 0 { "," } else { "" };
            write!(out, "{sep}{x:.4},{y:.4},{z:.5}").unwrap();
            world.step(SAMPLE)?;
        }
        out.push_str("]}");
        Ok(out)
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let size = CHIPS.div_ceil(threads);
    let paths = std::thread::scope(|scope| {
        let running: Vec<_> = worlds
            .chunks_mut(size)
            .map(|part| scope.spawn(|| part.iter_mut().map(follow).collect::<Result<Vec<_>, _>>()))
            .collect();
        running
            .into_iter()
            .map(|t| t.join().expect("chip thread"))
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(format!("[{}]", paths.concat().join(",")))
}

fn momentum(bodies: &[Body]) -> (V, V) {
    let mut linear = [0.0; 3];
    let mut angular = [0.0; 3];
    for b in bodies.iter().filter(|b| b.mass > 0.0) {
        let p = mul(b.velocity, b.mass);
        linear = add(linear, p);
        angular = add(angular, cross(b.position, p));
        if let Some(tensor) = &b.mesh_inertia_tensor {
            let [w, x, y, z] = b.orientation;
            let turn = |v: V, s: f64| {
                let axis = mul([x, y, z], s);
                let t = cross(axis, v);
                add(v, mul(add(mul(t, w), cross(axis, t)), 2.0))
            };
            angular = add(
                angular,
                turn(tensor.momentum(turn(b.angular_velocity, -1.0)), 1.0),
            );
        }
    }
    (linear, angular)
}

fn energy(bodies: &[Body]) -> f64 {
    bodies
        .iter()
        .filter(|b| b.mass > 0.0)
        .map(|b| {
            let mut alone = b.clone();
            alone.velocity = [0.0; 3];
            let spin = dot(momentum(&[alone]).1, b.angular_velocity);
            0.5 * b.mass * dot(b.velocity, b.velocity)
                + 0.5 * spin
                + 9.80665 * b.mass * b.position[2]
        })
        .sum()
}

fn lowest(body: &Body) -> f64 {
    let Shape::Mesh(mesh) = &body.shape else {
        return 0.0;
    };
    mesh.vertices()
        .iter()
        .map(|&v| body.world_point(v)[2])
        .fold(f64::INFINITY, f64::min)
}

fn write_solid(out: &mut String, solid: &Solid, centre: V) {
    out.push_str("{\"v\":[");
    for (i, v) in solid.vertices.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        write!(out, "{sep}{:.6},{:.6},{:.6}", v[0], v[1], v[2]).unwrap();
    }
    out.push_str("],\"f\":[");
    for (i, f) in solid.faces.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        write!(out, "{sep}{},{},{}", f[0], f[1], f[2]).unwrap();
    }
    out.push_str("],\"k\":[");
    for (i, k) in solid.kinds.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        write!(out, "{sep}{k}").unwrap();
    }
    write!(
        out,
        "],\"centre\":[{:.9},{:.9},{:.9}]}}",
        centre[0], centre[1], centre[2]
    )
    .unwrap();
}

fn write_pose(out: &mut String, bodies: &[Body]) {
    out.push('[');
    for (i, b) in bodies.iter().enumerate() {
        let (p, q) = (b.position, b.orientation);
        let sep = if i > 0 { "," } else { "" };
        write!(
            out,
            "{sep}{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5}",
            p[0], p[1], p[2], q[0], q[1], q[2], q[3]
        )
        .unwrap();
    }
    out.push(']');
}

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "vase_shatter.json".into());
    let gravity = [0.0, 0.0, -9.80665];
    let floor = || {
        let mut plane = Body::plane([0.0, 0.0, 1.0], 0.0);
        plane.restitution = BOUNCE;
        plane.friction = SLIDE;
        plane
    };
    let surface = vase();
    let whole = thicken(&surface.points, &surface.faces);
    let mesh = Mesh::new(whole.vertices.clone(), whole.faces.clone())?;
    let volume = volume(&mesh);
    let mut vase = Body::uniform_mesh(mesh, volume * DENSITY)?;
    let vase_centre = vase.position;
    // Tipped over, as if knocked off a shelf.
    let tilt: f64 = 0.16;
    vase.orientation = [(0.5 * tilt).cos(), 0.0, (0.5 * tilt).sin(), 0.0];
    vase.angular_velocity = [0.25, 0.62, 0.5];
    vase.velocity = [0.22, 0.0, 0.0];
    vase.position = [0.0; 3];
    vase.position[2] = DROP - lowest(&vase);
    vase.restitution = 0.2;
    println!(
        "vase: {:.3} kg, {:.0} cm3 of ceramic",
        vase.mass,
        volume * 1e6
    );

    let mut world = World::new(gravity);
    world.add(floor());
    world.add(vase);
    let mut before_break = String::from("[");
    let mut frames = 0;
    let (broken_at, parent, share) = loop {
        if frames > 0 {
            before_break.push(',');
        }
        write_pose(&mut before_break, &world.bodies()[1..]);
        frames += 1;
        let last = world.bodies()[1].clone();
        world.step(SAMPLE)?;
        let now = &world.bodies()[1];
        let change = sub(sub(now.velocity, last.velocity), mul(gravity, SAMPLE));
        let impulse = norm(change) * now.mass;
        if impulse > STRENGTH {
            // The floor delivers the breaking impulse; the rest of the impact
            // acts on the shards.
            let share = STRENGTH / impulse;
            let mut parent = last;
            parent.velocity = add(parent.velocity, mul(change, share));
            let spin = sub(now.angular_velocity, parent.angular_velocity);
            parent.angular_velocity = add(parent.angular_velocity, mul(spin, share));
            println!(
                "impact at {:.4} s, {impulse:.2} N s available, breaks at {STRENGTH} N s",
                world.time()
            );
            break (world.time() - SAMPLE, parent, share);
        }
        if world.time() > 2.0 {
            return Err("the vase did not break".into());
        }
    };
    assert!((0.0..=1.0).contains(&share));

    // The lowest point of the vase takes the hit.
    let outside: Vec<V> = surface
        .points
        .iter()
        .map(|p| add(p.at, mul(p.normal, p.half)))
        .collect();
    let height = |p: V| parent.world_point(sub(p, vase_centre))[2];
    let struck = *outside
        .iter()
        .min_by(|a, b| height(**a).total_cmp(&height(**b)))
        .unwrap();

    let struck_at = parent.world_point(sub(struck, vase_centre));
    let mut random = Random(20);
    let mut seeds: Vec<V> = Vec::new();
    let mut room: Vec<f64> = Vec::new();
    for _ in 0..60_000 {
        let point = surface.points[(random.next() * surface.points.len() as f64) as usize].at;
        let vary = 0.7 + 1.2 * random.next();
        let spacing = (vary * (0.0080 + 0.21 * norm(sub(point, struck)))).clamp(0.0075, 0.062);
        if seeds
            .iter()
            .zip(&room)
            .all(|(&s, &r)| far_apart(s, point) > spacing.min(r).max(0.5 * spacing.max(r)))
        {
            seeds.push(point);
            room.push(spacing);
        }
    }
    // A cell that falls apart or is lost between two mesh points goes to its
    // neighbours.
    let placed = seeds.len();
    let cells = loop {
        let shapes = cut(&surface, &seeds, WAVINESS);
        let straight = cut(&surface, &seeds, 0.0);
        let mut cells = Vec::new();
        for k in 0..seeds.len() {
            match shard(&shapes, &straight, k, &seeds, &mut random) {
                Ok(cell) => cells.push(cell),
                Err(e) => {
                    println!("cell {k}: {e}");
                    break;
                }
            }
        }
        if cells.len() == seeds.len() {
            break cells;
        }
        seeds.remove(cells.len());
    };
    println!("{} of {placed} cells merged", placed - cells.len());

    let mut shards = Vec::new();
    let mut solids = Vec::new();
    for (mut shard, solid) in cells {
        let centre = shard.position;
        shard.position = parent.world_point(sub(centre, vase_centre));
        shard.orientation = parent.orientation;
        shard.angular_velocity = parent.angular_velocity;
        shard.velocity = add(
            parent.velocity,
            cross(
                parent.angular_velocity,
                sub(shard.position, parent.position),
            ),
        );
        shard.restitution = BOUNCE;
        shard.friction = SLIDE;
        shard.rolling_friction = 0.04;
        shard.torsional_friction = 0.04;
        shards.push(shard);
        solids.push((solid, centre));
    }
    let mass: f64 = shards.iter().map(|b| b.mass).sum();
    let (p0, l0) = momentum(std::slice::from_ref(&parent));
    let (p1, l1) = momentum(&shards);
    println!(
        "{} shards, {:.3} kg, lightest {:.2} g, heaviest {:.1} g",
        shards.len(),
        mass,
        1e3 * shards.iter().map(|b| b.mass).fold(f64::INFINITY, f64::min),
        1e3 * shards.iter().map(|b| b.mass).fold(0.0, f64::max)
    );
    println!(
        "change at the break: mass {:.1e}, momentum {:.1e}, angular momentum {:.1e} (relative)",
        mass / parent.mass - 1.0,
        norm(sub(p1, p0)) / norm(p0),
        norm(sub(l1, l0)) / norm(l0).max(1e-9)
    );

    let mut world = World::new(gravity);
    // Hundreds of shards touch at once: take short steps instead of stopping at
    // the moment of every single impact.
    world.set_impact_location(false);
    world.set_solver_settings(SolverSettings {
        velocity_sweeps: Some(100),
        position_sweeps: Some(100),
    })?;
    world.add(floor());
    for shard in shards {
        world.add(shard);
    }
    for i in 1..world.bodies().len() {
        for j in i + 1..world.bodies().len() {
            world.set_pair_material(
                i,
                j,
                PairMaterial {
                    restitution: Some(0.5),
                    ..Default::default()
                },
            )?;
        }
    }
    let mut after = String::from("[");
    let mut top = energy(world.bodies());
    let (mut gain, mut sunk, mut capped, mut count) = (0.0_f64, 0.0_f64, 0, 0);
    let started = std::time::Instant::now();
    while broken_at + world.time() < DURATION {
        if count > 0 {
            after.push(',');
        }
        write_pose(&mut after, &world.bodies()[1..]);
        count += 1;
        for _ in 0..SUBSTEPS {
            let step = world
                .step(SAMPLE / SUBSTEPS as f64)
                .map_err(|e| format!("at {:.4} s: {e}", world.time()))?;
            capped += step.velocity_cap_hits + step.position_cap_hits;
        }
        let e = energy(world.bodies());
        gain = gain.max(e - top);
        top = top.min(e);
        sunk = world.bodies()[1..].iter().map(lowest).fold(sunk, f64::min);
        let fastest = world
            .bodies()
            .iter()
            .map(|b| norm(b.velocity))
            .fold(0.0, f64::max);
        if world.time() > 0.3 && fastest < 0.02 {
            println!("at rest after {:.2} s", world.time());
            break;
        }
        if count % 120 == 0 {
            println!(
                "{:.2} s: energy {e:.4} J, fastest {fastest:.2} m/s, wall {:.0} s",
                broken_at + world.time(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let mut reach: Vec<f64> = world.bodies()[1..]
        .iter()
        .map(|b| (b.position[0] - struck_at[0]).hypot(b.position[1] - struck_at[1]))
        .collect();
    reach.sort_by(f64::total_cmp);
    println!(
        "distance from impact: median {:.2} m, 90% {:.2} m, farthest {:.2} m",
        reach[reach.len() / 2],
        reach[reach.len() * 9 / 10],
        reach[reach.len() - 1]
    );
    println!(
        "largest energy gain {gain:.2e} J, deepest point {:.3} mm, solver budgets hit {capped} times",
        1e3 * sunk
    );

    let chips = chips(
        &parent,
        &surface,
        vase_centre,
        struck,
        count,
        &floor,
        &mut random,
    )?;

    let mut out = format!("{{\"sample\":{SAMPLE},\"broken_at\":{broken_at},\"whole\":");
    write_solid(&mut out, &whole, vase_centre);
    out.push_str(",\"shards\":[");
    for (i, (solid, centre)) in solids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_solid(&mut out, solid, *centre);
    }
    write!(
        out,
        "],\"before\":{before_break}],\"after\":{after}],\"chips\":{chips}}}"
    )
    .unwrap();
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    println!("wrote {path}");
    Ok(())
}
