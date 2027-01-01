//! Ball joints and hinges, compared with equations of motion that are solved
//! here in another way.

use physis_sim::contact::{Body, InertiaTensor, PairMaterial, World};
use physis_sim::geometry::Mesh;

type V = [f64; 3];
const G: f64 = 9.81;

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] + b[k])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}
fn scale(a: V, s: f64) -> V {
    a.map(|x| x * s)
}
fn norm(a: V) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// A box of this size, in m, with its real inertia.
fn slab(size: V, mass: f64, position: V) -> Body {
    let [x, y, z] = size.map(|s| 0.5 * s);
    let corners: Vec<V> = (0..8)
        .map(|k| {
            let side = |bit: usize, s: f64| if k >> bit & 1 == 1 { s } else { -s };
            [side(0, x), side(1, y), side(2, z)]
        })
        .collect();
    let faces = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let mut body = Body::moving_mesh(Mesh::new(corners, faces.to_vec()).unwrap(), mass);
    let [a, b, c] = size.map(|s| s * s * mass / 12.);
    let inertia = InertiaTensor::new([b + c, a + c, a + b, 0., 0., 0.]).unwrap();
    body.mesh_inertia_tensor = Some(inertia);
    body.position = position;
    body
}

/// Something fixed to hang things from, too far away to touch them.
fn ground() -> Body {
    Body::plane([0., 0., 1.], -100.)
}

fn run(world: &mut World, seconds: f64, step: f64) {
    for _ in 0..(seconds / step).round() as usize {
        world.step(step).unwrap();
    }
}

fn energy(world: &World) -> f64 {
    let mut sum = 0.;
    for body in world.bodies().iter().filter(|body| body.mass > 0.) {
        let v = body.velocity;
        sum += 0.5 * body.mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        sum -= body.mass
            * (0..3)
                .map(|k| world.gravity[k] * body.position[k])
                .sum::<f64>();
        if let Some(inertia) = &body.mesh_inertia_tensor {
            let w = spin_inside(body);
            let l = inertia.momentum(w);
            sum += 0.5 * (w[0] * l[0] + w[1] * l[1] + w[2] * l[2]);
        }
    }
    sum
}

/// Spin in the coordinates of the body.
fn spin_inside(body: &Body) -> V {
    let [w, x, y, z] = body.orientation;
    let axis = [-x, -y, -z];
    let p = body.angular_velocity;
    let once = cross(axis, p);
    add(p, scale(add(scale(once, w), cross(axis, once)), 2.))
}

/// Runge-Kutta steps of a small system.
fn integrate<const N: usize>(
    mut y: [f64; N],
    seconds: f64,
    steps: usize,
    rate: impl Fn([f64; N]) -> [f64; N],
) -> [f64; N] {
    let h = seconds / steps as f64;
    let ahead = |y: [f64; N], k: [f64; N], h: f64| std::array::from_fn(|i| y[i] + h * k[i]);
    for _ in 0..steps {
        let a = rate(y);
        let b = rate(ahead(y, a, 0.5 * h));
        let c = rate(ahead(y, b, 0.5 * h));
        let d = rate(ahead(y, c, h));
        y = std::array::from_fn(|i| y[i] + h / 6. * (a[i] + 2. * b[i] + 2. * c[i] + d[i]));
    }
    y
}

/// A bar that swings from one end far beyond small angles. With the angle from
/// straight down, `angle'' = -3 g / (2 L) sin(angle)` plus what its thickness
/// adds to the inertia.
#[test]
fn a_hinged_bar_swings_like_a_pendulum() {
    let (size, mass) = ([1.0, 0.04, 0.06], 2.0);
    let mut world = World::new([0., 0., -G]);
    let hook = world.add(ground());
    let bar = world.add(slab(size, mass, [0.; 3]));
    world
        .add_hinge(hook, bar, [-0.5, 0., 0.], [0., 1., 0.], 0.05)
        .unwrap();
    let start = energy(&world);
    let inertia = mass / 12. * (1. + 0.06 * 0.06) + mass * 0.25;
    let pull = mass * G * 0.5 / inertia;
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut worst: f64 = 0.;
    for k in 1..=30 {
        run(&mut world, 0.1, 1e-3);
        let t = 0.1 * f64::from(k);
        let [angle, spin] = integrate([quarter, 0.], t, 20_000, |[a, w]| [w, -pull * a.sin()]);
        let body = &world.bodies()[bar];
        let expected = [0.5 * angle.sin() - 0.5, 0., -0.5 * angle.cos()];
        worst = worst.max(norm(sub(body.position, expected)));
        assert!((body.angular_velocity[1] + spin).abs() < 2e-4, "{t}");
        assert!(body.angular_velocity[0].abs() + body.angular_velocity[2].abs() < 1e-9);
        assert!((energy(&world) - start).abs() < 2e-5 * mass * G, "{t}");
        let end = body.world_point([-0.5, 0., 0.]);
        assert!(norm(sub(end, [-0.5, 0., 0.])) < 1e-12);
    }
    assert!(worst < 5e-5, "{worst}");
}

/// Half the step leaves a quarter of the error.
#[test]
fn the_error_of_a_pendulum_shrinks_with_the_square_of_the_step() {
    let place = |step: f64| {
        let mut world = World::new([0., 0., -G]);
        let hook = world.add(ground());
        let bar = world.add(slab([1.0, 0.04, 0.06], 2.0, [0.; 3]));
        world
            .add_hinge(hook, bar, [-0.5, 0., 0.], [0., 1., 0.], 0.05)
            .unwrap();
        run(&mut world, 1.0, step);
        world.bodies()[bar].position
    };
    let exact = place(1.25e-4);
    let [coarse, fine] = [4e-3, 2e-3].map(|step| norm(sub(place(step), exact)));
    assert!((3.5..4.5).contains(&(coarse / fine)), "{coarse} {fine}");
}

/// Two bars in a row, which move chaotically, follow their equations of motion.
#[test]
fn two_hinged_bars_are_a_double_pendulum() {
    let (length, mass) = (0.5, 1.0);
    let size = [length, 0.02, 0.02];
    let mut world = World::new([0., 0., -G]);
    let hook = world.add(ground());
    let first = world.add(slab(size, mass, [0.25, 0., 0.]));
    let second = world.add(slab(size, mass, [0.75, 0.03, 0.]));
    let axis = [0., 1., 0.];
    world.add_hinge(hook, first, [0.; 3], axis, 0.05).unwrap();
    world
        .add_hinge(first, second, [0.5, 0.015, 0.], axis, 0.05)
        .unwrap();
    // Lagrange's equations for the angles from straight down.
    let own = mass * length * length * (1. + 0.04 * 0.04) / 12.;
    let arm = 0.5 * length;
    let rate = |[a, b, p, q]: [f64; 4]| {
        let m11 = own + mass * arm * arm + mass * length * length;
        let m22 = own + mass * arm * arm;
        let m12 = mass * length * arm * (a - b).cos();
        let turn = mass * length * arm * (a - b).sin();
        let f1 = -turn * q * q - (mass * arm + mass * length) * G * a.sin();
        let f2 = turn * p * p - mass * arm * G * b.sin();
        let det = m11 * m22 - m12 * m12;
        [
            p,
            q,
            (m22 * f1 - m12 * f2) / det,
            (m11 * f2 - m12 * f1) / det,
        ]
    };
    let quarter = std::f64::consts::FRAC_PI_2;
    run(&mut world, 1.2, 5e-4);
    let [a, b, ..] = integrate([quarter, quarter, 0., 0.], 1.2, 40_000, rate);
    let elbow = [length * a.sin(), 0., -length * a.cos()];
    let expected = add(elbow, [arm * b.sin(), 0.03, -arm * b.cos()]);
    let got = world.bodies()[second].position;
    assert!(norm(sub(got, expected)) < 2e-3, "{got:?} {expected:?}");
}

/// A gate with a leaning hinge feels only the part of gravity across the hinge.
#[test]
fn a_leaning_hinge_slows_the_swing() {
    let lean: f64 = 0.3;
    let mut world = World::new([0., 0., -G]);
    let axis = [lean.sin(), 0., lean.cos()];
    let hook = world.add(ground());
    let gate = world.add(slab([0.02, 1.0, 0.02], 3.0, [0., 0.5, 0.]));
    // The gate lies across the hinge and falls towards its lowest place.
    world.add_hinge(hook, gate, [0.; 3], axis, 0.1).unwrap();
    // (1 + w^2) / 12 + 1 / 4 of its mass, for a width w of 2 cm.
    let pull = 1.5 * G * lean.sin() / (1. + 0.25 * 0.02 * 0.02);
    run(&mut world, 1.0, 1e-3);
    let quarter = std::f64::consts::FRAC_PI_2;
    let [angle, _] = integrate([quarter, 0.], 1.0, 20_000, |[a, w]| [w, -pull * a.sin()]);
    // Its lowest place points down the slope of the plane across the hinge.
    let down = [lean.cos(), 0., -lean.sin()];
    let down = if down[2] < 0. { down } else { scale(down, -1.) };
    let side = [0., 1., 0.];
    let expected = add(
        scale(down, 0.5 * angle.cos()),
        scale(side, 0.5 * angle.sin()),
    );
    let got = world.bodies()[gate].position;
    assert!(norm(sub(got, expected)) < 2e-4, "{got:?} {expected:?}");
}

/// Two bars on a ball joint, thrown without gravity: nothing outside acts.
#[test]
fn a_thrown_pair_keeps_its_momentum() {
    let mut world = World::new([0.; 3]);
    let mut a = slab([0.3, 0.03, 0.05], 0.7, [0.1, 0., 0.]);
    let mut b = slab([0.04, 0.2, 0.02], 0.2, [0.55, 0.1, 0.]);
    let joint = [0.55, 0., 0.];
    a.velocity = [1.0, -2.0, 0.5];
    a.angular_velocity = [3.0, 2.0, -4.0];
    b.angular_velocity = [-2.0, 6.0, 1.0];
    let at = |body: &Body| {
        add(
            body.velocity,
            cross(body.angular_velocity, sub(joint, body.position)),
        )
    };
    b.velocity = add(b.velocity, sub(at(&a), at(&b)));
    let pair = [world.add(a), world.add(b)];
    world.add_pin(pair[0], pair[1], joint, None).unwrap();
    assert!(world.pin_mismatch() < 1e-12);
    let momenta = |world: &World| {
        let mut sums = [[0.; 3]; 2];
        for body in world.bodies() {
            let push = scale(body.velocity, body.mass);
            sums[0] = add(sums[0], push);
            let inertia = body.mesh_inertia_tensor.as_ref().unwrap();
            let own = inertia.momentum(spin_inside(body));
            let [w, x, y, z] = body.orientation;
            let once = cross([x, y, z], own);
            let own = add(own, scale(add(scale(once, w), cross([x, y, z], once)), 2.));
            sums[1] = add(sums[1], add(own, cross(body.position, push)));
        }
        sums
    };
    let (before, start) = (momenta(&world), energy(&world));
    run(&mut world, 1.0, 1e-3);
    let after = momenta(&world);
    assert!(norm(sub(after[0], before[0])) < 1e-11);
    assert!(
        norm(sub(after[1], before[1])) < 1e-9,
        "{after:?} {before:?}"
    );
    assert!((energy(&world) / start - 1.).abs() < 1e-5);
}

/// The hinge pulls with the weight and what keeps the bar on its circle.
#[test]
fn the_hinge_carries_five_halves_of_the_weight_at_the_lowest_point() {
    let mut world = World::new([0., 0., -G]);
    let hook = world.add(ground());
    let bar = world.add(slab([1.0, 1e-3, 1e-3], 2.0, [0.; 3]));
    world
        .add_hinge(hook, bar, [-0.5, 0., 0.], [0., 1., 0.], 0.05)
        .unwrap();
    while world.bodies()[bar].position[0] > -0.5 {
        world.step(1e-3).unwrap();
    }
    let pull = world
        .pin_pushes()
        .iter()
        .fold([0.; 3], |sum, push| add(sum, push.impulse));
    // Released level: m g + 3 g / L * m L / 2, downwards on the hook.
    assert!((pull[2] / 1e-3 / (2.0 * G) + 2.5).abs() < 1e-3, "{pull:?}");
}

/// A hit at two thirds of the length passes nothing on to the hinge, and one
/// nearer to the end kicks it backwards.
#[test]
fn a_bat_has_a_sweet_spot() {
    let kick = |from_hinge: f64| {
        let mut world = World::new([0.; 3]);
        let hook = world.add(ground());
        let bar = world.add(slab([1.0, 1e-3, 1e-2], 1.0, [0.; 3]));
        world
            .add_hinge(hook, bar, [-0.5, 0., 0.], [0., 1., 0.], 0.05)
            .unwrap();
        let mut ball = Body::sphere([from_hinge - 0.5, 0., 0.1], 0.02, 0.1);
        ball.velocity = [0., 0., -4.];
        let ball = world.add(ball);
        let law = |_: &_| PairMaterial {
            restitution: Some(0.5),
            friction: Some(0.),
            ..PairMaterial::default()
        };
        let mut pull = 0.;
        let mut hits = 0;
        for _ in 0..40 {
            let (_, events) = world.step_with(1e-3, &law).unwrap();
            hits += events.len();
            let pushes = world.pin_pushes().iter();
            pull += pushes.map(|push| push.impulse[2]).sum::<f64>();
            if hits > 0 {
                break;
            }
        }
        assert!(hits > 0);
        pull / (0.1 * (4. + world.bodies()[ball].velocity[2]))
    };
    // What the ground gets, per impulse of the hit. The bar turns with 3 J x / (m
    // L^2), so its middle takes 3/2 of the part of the length from the hit.
    for part in [0.5, 2. / 3., 0.95] {
        let expected = 1.5 * part - 1.;
        assert!(
            (kick(part) - expected).abs() < 2e-3,
            "{} {part}",
            kick(part)
        );
    }
}

/// A door that swings against a stop comes back, and the hinge holds.
#[test]
fn a_door_bounces_off_a_stop() {
    let mut world = World::new([0., 0., -G]);
    let post = world.add(Body::cuboid([-0.05, 0., 1.0], [0.03, 0.03, 1.0], 0.));
    let mut door = slab([0.8, 0.04, 2.0], 20.0, [0.4, 0., 1.0]);
    door.angular_velocity = [0., 0., 2.0];
    door.velocity = [0., 0.8, 0.];
    let door = world.add(door);
    world.add(Body::cuboid([0.0, 0.7, 1.0], [0.05, 0.05, 0.2], 0.));
    // Two hinges, as on a real door. Together they hold more than needed.
    for height in [0.3, 1.7] {
        world
            .add_hinge(post, door, [0., 0., height], [0., 0., 1.], 0.1)
            .unwrap();
    }
    assert!(world.pin_mismatch() < 1e-12);
    let law = |_: &_| PairMaterial {
        restitution: Some(0.5),
        friction: Some(0.3),
        ..PairMaterial::default()
    };
    let mut lost = 0.;
    let start = energy(&world);
    for _ in 0..1500 {
        let (_, events) = world.step_with(1e-3, &law).unwrap();
        lost += events.iter().map(|event| event.energy_lost).sum::<f64>();
    }
    let spin = world.bodies()[door].angular_velocity;
    assert!((spin[2] + 1.0).abs() < 1e-3, "{spin:?}");
    assert!(spin[0].abs() + spin[1].abs() < 1e-9);
    assert!((start - energy(&world) - lost).abs() < 1e-3 * lost);
    let hinge = world.bodies()[door].world_point([-0.4, 0., 0.7]);
    assert!(norm(sub(hinge, [0., 0., 1.7])) < 1e-10, "{hinge:?}");
}

#[test]
fn impossible_pins_are_refused() {
    let mut world = World::new([0., 0., -G]);
    let a = world.add(ground());
    let b = world.add(slab([1., 0.1, 0.1], 1., [1., 0., 0.]));
    let ball = world.add(Body::sphere([0., 0., 1.], 0.1, 1.));
    let at = [0.5, 0., 0.];
    assert!(world.add_pin(a, a, at, None).is_err());
    assert!(world.add_pin(a, 7, at, None).is_err());
    assert!(world.add_pin(a, b, [f64::NAN, 0., 0.], None).is_err());
    assert!(world.add_pin(a, b, at, Some([0.; 3])).is_err());
    assert!(world.add_hinge(a, b, at, [0., 0., 1.], 0.).is_err());
    // How far a ball has turned is not known.
    assert!(world.add_pin(a, ball, at, None).is_err());
    assert!(world.add_pin(a, ball, [0., 0., 1.], None).is_ok());
    assert!(world.add_link(a, b, 1., None).is_err());
    assert!(world.add_slider(a, b, [1., 0., 0.], None).is_err());
}

#[test]
fn speeds_can_be_matched_after_one_was_set() {
    let mut world = World::new([0.; 3]);
    let plank = |x| slab([1., 0.2, 0.1], 2., [x, 0., 0.]);
    let (a, b) = (world.add(plank(0.)), world.add(plank(1.)));
    world
        .add_hinge(a, b, [0.5, 0., 0.], [0., 1., 0.], 0.1)
        .unwrap();
    world.body_mut(a).unwrap().velocity = [0., 0., 1.];
    assert!((world.pin_mismatch() - 1.).abs() < 1e-12);
    world.match_pins().unwrap();
    assert!(world.pin_mismatch() < 1e-12);
    // The momentum stays, and nothing was given to the pair.
    let bodies = world.bodies();
    let up: f64 = [a, b].iter().map(|&k| 2. * bodies[k].velocity[2]).sum();
    assert!((up - 2.).abs() < 1e-12);
    assert!(bodies[a].velocity[2] < 1. && bodies[b].velocity[2] > 0.);
}

/// What is left of a second after many steps can be as short as 4e-16 s. The rounding
/// error of a position, divided by such a time, is a speed of metres per second, and a
/// contact would bounce from it.
#[test]
fn vanishing_steps_add_no_energy() {
    for shift in [[0., 0., 1.6e-14], [0., 0., -1.6e-14], [1.6e-14, 0., 0.]] {
        let mut world = World::new([0., 0., -G]);
        let hook = [3., -2., 0.02];
        let post = world.add(Body::sphere(add(hook, [0., 0., 1.]), 0.01, 0.));
        let mut table = slab([2., 2., 0.1], 1., [3., -2., -0.05]);
        let mut bar = slab([0.5, 0.03, 0.04], 1., add(hook, [0.25, 0., 0.]));
        (table.mass, table.restitution, bar.restitution) = (0., 0.4, 0.4);
        table.mesh_inertia_tensor = None;
        let table = world.add(table);
        let bar = world.add(bar);
        world
            .add_hinge(post, bar, hook, [0., 1., 0.], 0.02)
            .unwrap();
        for _ in 0..200 {
            world.step(1e-3).unwrap();
        }
        // The bar touches the table, and its hinge still counts as closed.
        world.body_mut(table).unwrap().position[2] += 1e-12;
        let moved = world.body_mut(bar).unwrap();
        moved.position = add(moved.position, shift);
        let before = moved.velocity;
        let contacts = world.step(4e-16).unwrap().contacts;
        assert!(contacts > 0);
        let jump = norm(sub(world.bodies()[bar].velocity, before));
        assert!(jump < 1e-6, "shift {shift:?}: {jump} m/s");
    }
}
