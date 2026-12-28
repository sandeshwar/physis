//! Free symmetric tops have a closed-form solution. For a general tensor,
//! angular momentum in the world frame and kinetic energy are invariants.
use physis_sim::{
    contact::{Body, InertiaTensor, Shape, World},
    geometry::Mesh,
};

type V = [f64; 3];

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

fn tetra() -> Mesh {
    Mesh::new(
        vec![[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap()
}

#[test]
fn uniform_tetrahedron_has_signed_products_and_preserves_placement() {
    let mesh = tetra();
    for reverse in [true, false] {
        let mut faces = mesh.triangles().to_vec();
        if reverse {
            for face in &mut faces {
                face.swap(1, 2);
            }
        }
        let b =
            Body::uniform_mesh(Mesh::new(mesh.vertices().to_vec(), faces).unwrap(), 2.).unwrap();
        assert_eq!(b.position, [0.25; 3]);
        let Shape::Mesh(local) = &b.shape else {
            panic!()
        };
        for (&a, &p) in local.vertices().iter().zip(mesh.vertices()) {
            assert_eq!(b.world_point(a), p);
        }
        let tensor = b.mesh_inertia_tensor.as_ref().unwrap();
        // E[x²]=1/10 and E[xy]=1/20 over the unit simplex.
        for (actual, exact) in tensor
            .momentum([1., 0., 0.])
            .into_iter()
            .zip([0.15, 0.025, 0.025])
        {
            near(actual, exact, 1e-13);
        }
    }
}

#[test]
fn uniform_import_matches_exact_bar_inertia_far_from_origin() {
    let position = [1e5, -2e5, 3e5];
    let bar = Mesh::from_obj(include_str!("../../../examples/simulation/bar.obj"))
        .unwrap()
        .transformed([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], position)
        .unwrap();
    let b = Body::uniform_mesh(bar, 3.).unwrap();
    assert_eq!(b.position, position);
    let tensor = b.mesh_inertia_tensor.unwrap();
    for (actual, exact) in tensor.momentum([1.; 3]).into_iter().zip([0.1, 0.37, 0.45]) {
        near(actual, exact, 1e-10);
    }
}

#[test]
fn uniform_mesh_rejects_invalid_mass_and_ambiguous_interiors() {
    for mass in [0., -1., f64::NAN] {
        assert!(Body::uniform_mesh(tetra(), mass).is_err());
    }
    let mesh = tetra();
    let open = Mesh::new(mesh.vertices().to_vec(), mesh.triangles()[..3].to_vec()).unwrap();
    assert!(Body::uniform_mesh(open, 1.).is_err());
    let mut vertices = mesh.vertices().to_vec();
    let mut faces = mesh.triangles().to_vec();
    vertices.extend(mesh.vertices().iter().map(|v| v.map(|x| x + 2.)));
    faces.extend(mesh.triangles().iter().map(|t| t.map(|i| i + 4)));
    let pair = Mesh::new(vertices, faces).unwrap();
    pair.validate_solid().unwrap();
    assert!(Body::uniform_mesh(pair, 1.).is_err());
}

fn dot(a: V, b: V) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn plate(entries: [f64; 6]) -> Body {
    let mesh = Mesh::from_obj("v 0 -2 -2\nv 0 2 -2\nv 0 2 2\nv 0 -2 2\nf 1 2 3 4").unwrap();
    let mut b = Body::moving_mesh(mesh, 2.);
    b.mesh_inertia_tensor = Some(InertiaTensor::new(entries).unwrap());
    b.friction = 0.;
    b.restitution = 1.;
    b
}

fn momentum(b: &Body) -> V {
    let axes: [[f64; 3]; 3] = std::array::from_fn(|i| {
        let mut axis = [0.; 3];
        axis[i] = 1.;
        let p = b.world_point(axis);
        std::array::from_fn(|k| p[k] - b.position[k])
    });
    let velocity = axes.map(|a| dot(a, b.angular_velocity));
    let local = b.mesh_inertia_tensor.as_ref().unwrap().momentum(velocity);
    std::array::from_fn(|i| dot(axes.map(|axis| axis[i]), local))
}

#[test]
fn symmetric_top_agrees_with_exact_precession() {
    // For I1=I2=2, omega precesses about L=(2,0,6) at |L|/2.
    let mut w = World::new([0.; 3]);
    let mut b = plate([2., 2., 3., 0., 0., 0.]);
    b.angular_velocity = [1., 0., 2.];
    w.add(b);
    let t = 2.;
    w.step(t).unwrap();
    let b = &w.bodies()[0];
    let (s, c) = (10_f64.sqrt() * t).sin_cos();
    let exact = [0.7 + 0.3 * c, s / 10_f64.sqrt(), 2.1 - 0.1 * c];
    for (u, v) in b.angular_velocity.into_iter().zip(exact) {
        near(u, v, 1e-6);
    }
}

#[test]
fn slender_top_handles_a_million_to_one_inertia_ratio() {
    let mut w = World::new([0.; 3]);
    let mut b = plate([1e-6, 1., 1., 0., 0., 0.]);
    b.angular_velocity = [1., 2., 0.];
    let initial = momentum(&b);
    w.add(b);
    // The symmetric axis precesses around L at |L| / I_perp.
    let t = 2.;
    assert!(w.step(t).unwrap().substeps < 130);
    let b = &w.bodies()[0];
    let speed = dot(initial, initial).sqrt();
    near(
        b.angular_velocity[2],
        (1e-6 - 1.) * 2. / speed * (t * speed).sin(),
        2e-6,
    );
    for (a, b) in momentum(b).into_iter().zip(initial) {
        near(a, b, 1e-11);
    }
}

#[test]
fn triaxial_top_preserves_world_momentum_and_energy() {
    let mut w = World::new([0.; 3]);
    let mut b = plate([2., 2.3, 3., 0.2, -0.15, 0.3]);
    b.angular_velocity = [0.6, 1.5, -3.];
    b.orientation = [0.5, -0.5, 0.5, 0.5];
    let angular = momentum(&b);
    let twice_energy = dot(angular, b.angular_velocity);
    w.add(b);
    for _ in 0..1000 {
        w.step(0.013).unwrap();
        let b = &w.bodies()[0];
        let current = momentum(b);
        for (a, b) in current.into_iter().zip(angular) {
            near(a, b, 1e-10);
        }
        near(dot(current, b.angular_velocity), twice_energy, 1e-9);
    }
}

#[test]
fn impulse_uses_full_inverse_rotated_into_world_frame() {
    use std::f64::consts::FRAC_1_SQRT_2 as c;
    let mut w = World::new([0.; 3]);
    let mut b = plate([2., 3., 4., 0.5, 0., 0.]);
    b.orientation = [c, c, 0., 0.]; // +90° about x, local y maps to world z
    let mut sphere = Body::sphere([-0.5, 1., 0.], 0.5, 1.);
    sphere.velocity = [3., 0., 0.];
    sphere.restitution = 1.;
    w.add(b);
    w.add(sphere);
    assert!(w.step(1e-8).unwrap().contacts > 0);
    // In local coordinates the angular impulse is (0,-j,0). The xy
    // submatrix of I^-1 is [[12,-2],[-2,8]] / 23.
    let j = 6. / (1. + 0.5 + 8. / 23.);
    let b = &w.bodies()[0];
    near(b.velocity[0], 0.5 * j, 1e-12);
    near(w.bodies()[1].velocity[0], 3. - j, 1e-12);
    near(b.angular_velocity[0], 2. * j / 23., 1e-8);
    near(b.angular_velocity[2], -8. * j / 23., 1e-8);
    near(momentum(b)[2], -j, 1e-11);
    w.step(1.).unwrap();
    let b = &w.bodies()[0];
    near(momentum(b)[2], -j, 1e-10);
    let energy2 =
        2. * dot(b.velocity, b.velocity) + dot(momentum(b), b.angular_velocity) + (3. - j).powi(2);
    near(energy2, 9., 1e-10);
}

#[test]
fn friction_at_end_of_slender_body_ignores_axial_inertia() {
    let mut w = World::new([0.; 3]);
    let mut b = plate([1., 1e-6, 1., 0., 0., 0.]);
    b.friction = 1.;
    let mut sphere = Body::sphere([-0.5, 1., 0.], 0.5, 1.);
    sphere.velocity = [3., 0., 1.];
    sphere.friction = 1.;
    sphere.restitution = 1.;
    w.add(b);
    w.add(sphere);
    w.step(1e-8).unwrap();
    // Effective tangential inverse mass is 1/2 + 1 + 1 + 5/2 = 5.
    // Sticking therefore needs a 0.2 N s impulse along z.
    let b = &w.bodies()[0];
    near(b.velocity[2], 0.1, 1e-10);
    near(w.bodies()[1].velocity[2], 0.8, 1e-10);
    near(b.angular_velocity[0], 0.2, 1e-10);
}

#[test]
fn tensor_checks_reject_invalid_states_and_leave_the_world_unchanged() {
    for bad in [
        [1., 1., 3., 0., 0., 0.],  // positive definite but physically impossible
        [1., 1., 1., 0.7, 0., 0.], // rotated principal moments violate triangle inequality
        [1., 1., 1., 1., 0., 0.],  // singular
        [1., 1., 1., 0., 0., f64::NAN],
        [0.; 6],
    ] {
        assert!(InertiaTensor::new(bad).is_err(), "{bad:?}");
    }
    let tensor = [1., 2., 3., 0., 0., 0.]; // equality valid in planar case
    let mut fixed = plate(tensor);
    fixed.mass = 0.;
    let mut both = plate(tensor);
    both.mesh_inertia = Some(1.);
    let mut sphere = Body::sphere([0.; 3], 1., 1.);
    sphere.mesh_inertia_tensor = Some(InertiaTensor::new(tensor).unwrap());
    for b in [fixed, both, sphere] {
        let mut w = World::new([0.; 3]);
        w.add(b);
        assert!(w.step(1.).is_err());
        assert_eq!(w.time(), 0.);
    }
}
