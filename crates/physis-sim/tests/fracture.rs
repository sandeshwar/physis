use physis_sim::{
    contact::{Body, InertiaTensor, Shape, World},
    geometry::Mesh,
};
type V = [f64; 3];

fn bar() -> Mesh {
    Mesh::from_obj(include_str!("../../../examples/simulation/bar.obj")).unwrap()
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11, "{a} vs {b}")
}

fn check_closed(b: &Body) {
    let Shape::Mesh(m) = &b.shape else { panic!() };
    m.validate_solid().unwrap();
    assert!(m.contains([0.; 3]).unwrap());
    let mut used = vec![false; m.vertices().len()];
    for &i in m.triangles().iter().flatten() {
        used[i] = true;
    }
    assert!(used.iter().all(|&u| u));
}

#[test]
fn offset_cut_preserves_density_and_recovers_exact_rectangular_inertia() {
    for reverse in [false, true] {
        let mesh = bar();
        let mut faces = mesh.triangles().to_vec();
        if reverse {
            for f in &mut faces {
                f.swap(1, 2);
            }
        }
        let parent =
            Body::uniform_mesh(Mesh::new(mesh.vertices().to_vec(), faces).unwrap(), 3.).unwrap();
        let parts = parent.fracture([3., 0., 0.], 0.2).unwrap();
        for (b, (mass, length, c)) in parts.iter().zip([(2., 0.8, -0.2), (1., 0.4, 0.4)]) {
            check_closed(b);
            near(b.position[0], c);
            near(b.mass, mass);
            let [x, y, z] = b.mesh_inertia_tensor.as_ref().unwrap().momentum([1.; 3]);
            near(x, mass * (0.36 + 0.04) / 12.);
            near(y, mass * (length * length + 0.04) / 12.);
            near(z, mass * (length * length + 0.36) / 12.);
        }
    }
}

fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn dot(a: V, b: V) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Parent and pieces all have a quarter turn around the z axis.
fn totals(bodies: &[Body]) -> [f64; 8] {
    let mut result = [0.; 8];
    for b in bodies {
        let [x, y, z] = b.angular_velocity;
        let tensor = b.mesh_inertia_tensor.as_ref().unwrap();
        let [i, j, k] = tensor.momentum([y, -x, z]);
        let spin = [-j, i, k];
        let p = b.velocity.map(|v| v * b.mass);
        let orbital = cross(b.position, p);
        result[0] += b.mass;
        result[1] += 0.5 * (dot(b.angular_velocity, spin) + dot(b.velocity, p));
        for axis in 0..3 {
            result[2 + axis] += p[axis];
            result[5 + axis] += orbital[axis] + spin[axis];
        }
    }
    result
}

#[test]
fn moving_rotated_bar_preserves_mass_momenta_and_energy_for_oblique_cuts() {
    let mut parent = Body::uniform_mesh(bar(), 3.).unwrap();
    parent.position = [2., 1., -0.5];
    parent.velocity = [-1.2, -1., 2.4];
    parent.angular_velocity = [0.5, 2., -4.];
    let c = std::f64::consts::FRAC_1_SQRT_2;
    parent.orientation = [c, 0., 0., c];
    parent.restitution = 0.7;
    parent.friction = 0.2;
    let initial = totals(std::slice::from_ref(&parent));
    for n in 0..40 {
        let normal = [1., 0.03 * n as f64, -0.4];
        let parts = parent.fracture(normal, 0.125).unwrap();
        for b in &parts {
            assert_eq!(b.orientation, parent.orientation);
            assert_eq!(b.friction, parent.friction);
            assert_eq!(b.restitution, parent.restitution);
            check_closed(b);
        }
        for (x, y) in totals(&parts).into_iter().zip(initial) {
            near(x, y);
        }
    }
}

#[test]
fn cuts_through_vertices_edges_and_old_caps_stay_watertight() {
    let parent = Body::uniform_mesh(bar(), 3.).unwrap();
    for normal in [[1., 2., 0.], [1., 1., 3.]] {
        for p in parent.fracture(normal, 0.).unwrap() {
            check_closed(&p);
            near(p.mass, 1.5);
        }
    }
    let [half, _] = parent.fracture([1., 0., 0.], 0.).unwrap();
    for p in half.fracture([0., 1., 0.], 0.).unwrap() {
        check_closed(&p);
        near(p.mass, 0.75);
    }
}

#[test]
fn concave_cross_can_split_through_a_star_shaped_section() {
    let mesh = Mesh::from_obj(include_str!("../../../examples/simulation/cross.obj")).unwrap();
    let parent = Body::uniform_mesh(mesh, 2.1).unwrap();
    for p in parent.fracture([1., 0., 0.], 0.).unwrap() {
        near(p.mass, 1.05);
        check_closed(&p);
    }
}

#[test]
fn impact_then_separation_preserves_world_time_ids_and_linear_momentum() {
    let mut w = World::new([0.; 3]);
    let mut parent = Body::uniform_mesh(bar(), 3.).unwrap();
    parent.restitution = 0.8;
    parent.friction = 0.;
    w.add(parent);
    let mut ball = Body::sphere([0.45, 0., 0.7], 0.1, 1.);
    ball.velocity[2] = -5.;
    ball.restitution = 0.8;
    w.add(ball);
    w.step(0.101).unwrap();
    assert!(w.bodies()[0].velocity[2] * 3. < -2.);
    assert_eq!(w.fracture(0, [1., 0., 0.], 0.).unwrap(), [0, 2]);
    near(w.time(), 0.101);
    w.step(0.25).unwrap();
    assert!(w.bodies()[0].position[2] - w.bodies()[2].position[2] > 0.8);
    near(w.bodies().iter().map(|b| b.velocity[2] * b.mass).sum(), -5.);
}

#[test]
fn bad_cuts_inconsistent_inertia_and_live_rods_are_rejected_atomically() {
    let mut w = World::new([0.; 3]);
    let mut body = Body::uniform_mesh(bar(), 3.).unwrap();
    w.add(body.clone());
    w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    for (n, d) in [
        ([0.; 3], 0.),
        ([1., 0., 0.], 0.6),
        ([1., 0., 0.], 1.),
        ([1.; 3], f64::NAN),
    ] {
        assert!(w.fracture(0, n, d).is_err());
    }
    assert!(w.fracture(2, [1.; 3], 0.).is_err());
    assert!(w.fracture(1, [1.; 3], 0.).is_err());
    w.add_link(0, 1, 1., None).unwrap();
    assert!(w.fracture(0, [1.; 3], 0.).is_err());
    assert_eq!(w.bodies().len(), 2);
    assert_eq!(w.bodies()[0].mass, 3.);
    assert_eq!(w.time(), 0.);
    body.mesh_inertia_tensor = Some(InertiaTensor::new([1., 1., 1., 0., 0., 0.]).unwrap());
    assert!(body.fracture([1.; 3], 0.).is_err());
}
