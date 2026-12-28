use physis_sim::{
    contact::{Body, World},
    geometry::Mesh,
};

fn invariants(w: &World) -> ([f64; 3], [f64; 3], f64) {
    let mut linear = [0.; 3];
    let mut angular = [0.; 3];
    let mut energy = 0.;
    for b in w.bodies() {
        let inertia = b.mesh_inertia.unwrap();
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            linear[i] += b.mass * b.velocity[i];
            angular[i] += b.mass * (b.position[j] * b.velocity[k] - b.position[k] * b.velocity[j])
                + inertia * b.angular_velocity[i];
            energy +=
                0.5 * (b.mass * b.velocity[i].powi(2) + inertia * b.angular_velocity[i].powi(2));
        }
    }
    (linear, angular, energy)
}

#[test]
fn repeated_frictional_impacts_preserve_rotor_symmetry_and_momenta() {
    let mut w = World::new([0.; 3]);
    let mesh = Mesh::from_obj(include_str!("../../../examples/simulation/cross.obj")).unwrap();
    for s in [-1., 1.] {
        let mut b = Body::moving_mesh(mesh.clone(), 2.1);
        b.friction = 0.2;
        b.restitution = 0.85;
        b.mesh_inertia = Some(0.248);
        if s > 0. {
            b.orientation = [0.9659258262890683, 0., 0., -0.25881904510252074];
        }
        b.angular_velocity[2] = if s > 0. { -1. } else { 1.5 };
        b.position = [s, -0.08 * s, 0.];
        b.velocity = [-s, 0., 0.];
        w.add(b);
    }
    let (p0, l0, mut previous_energy) = invariants(&w);
    let mut impacts = 0;
    for _ in 0..90 {
        impacts += w.step(1. / 60.).unwrap().contacts;
        let (p, l, energy) = invariants(&w);
        for i in 0..3 {
            assert!((p[i] - p0[i]).abs() < 1e-10);
            assert!((l[i] - l0[i]).abs() < 1e-10);
        }
        assert!(energy <= previous_energy + 1e-10);
        previous_energy = energy;
        for body in w.bodies() {
            assert!(body.velocity[2].abs() < 1e-9);
            assert!(body.angular_velocity[0].abs() < 1e-9);
            assert!(body.angular_velocity[1].abs() < 1e-9);
        }
    }
    assert_eq!(impacts, 2);
}

#[test]
fn successive_impacts_of_different_arms_preserve_elastic_invariants() {
    let mesh = Mesh::from_obj(include_str!("../../../examples/simulation/cross.obj")).unwrap();
    // Each phase sets a different initial 3D spin. Some phases make two
    // different arms strike one another within a single internal step.
    for phase in [7., 8., 14., 18., 26., 30., 36., 40.] {
        let mut w = World::new([0.; 3]);
        for s in [-1., 1.] {
            let mut b = Body::moving_mesh(mesh.clone(), 2.1);
            b.mesh_inertia = Some(0.248);
            b.friction = 0.;
            b.restitution = 1.;
            b.position = [s, 0.13 * s, 0.07 * s];
            b.velocity = [-s, 0., 0.];
            let spin: f64 = phase * s;
            b.angular_velocity = [
                2. * spin.cos(),
                1.56 * (3. * spin).sin(),
                2.45 * (spin + 0.4).cos(),
            ];
            w.add(b);
        }
        let (p0, l0, e0) = invariants(&w);
        let mut impact = false;
        for i in 0..32 {
            let stats = w.step(0.05).unwrap();
            impact |= stats.contacts > 0;
            let (p, l, e) = invariants(&w);
            for k in 0..3 {
                assert!(
                    (l[k] - l0[k]).abs() < 1e-8,
                    "angular momentum at phase {phase}, frame {i}"
                );
                assert!(
                    (p[k] - p0[k]).abs() < 1e-8,
                    "momentum at phase {phase}, frame {i}"
                );
            }
            assert!((e - e0).abs() < 1e-8, "energy at phase {phase}, frame {i}");
        }
        assert!(impact);
    }
}
