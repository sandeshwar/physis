use physis_sim::{
    geometry::Mesh,
    optics::{Scene, interface},
};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12, "{a} != {b}");
}

#[test]
fn snell_fresnel_and_reversibility() {
    let normal = [0., 0., 1.];
    let normal_incidence = interface([0., 0., -3.], normal, 1., 1.5).unwrap();
    near(normal_incidence.reflectance, 0.04);
    assert_eq!(normal_incidence.reflected, normal);
    let incident = [0.5, 0., -3_f64.sqrt() / 2.];
    let split = interface(incident, [0., 0., -7.], 1., 1.5).unwrap();
    let transmitted = split.transmitted.unwrap();
    near(transmitted[0], 1. / 3.);
    near(transmitted[2], -8_f64.sqrt() / 3.);
    near(split.reflectance, 0.04152262597582152);
    let back = interface(transmitted.map(|v| -v), normal, 1.5, 1.).unwrap();
    near(back.reflectance, split.reflectance);
    for (i, v) in back.transmitted.unwrap().iter().enumerate() {
        near(*v, -incident[i]);
    }
    let matched = interface([1., 0., 0.], normal, 1.33, 1.33).unwrap();
    near(matched.reflectance, 0.);
    assert_eq!(matched.transmitted, Some([1., 0., 0.]));
}

#[test]
fn total_internal_reflection_keeps_power_and_medium() {
    let mut scene = Scene::new(1.).unwrap();
    scene.add_sphere([0.; 3], 1., 1.5).unwrap();
    // Every chord has the same impact parameter 0.8 > n_air / n_glass.
    let beam = scene.trace([0., 0.8, 0.], [1., 0., 0.], 8).unwrap();
    assert_eq!(beam.hits.len(), 8);
    assert!(!beam.escaped);
    near(beam.power, 1.);
    for hit in beam.hits {
        assert!(hit.reflected);
        near(hit.reflectance, 1.);
        near(hit.point[0].hypot(hit.point[1]), 1.);
    }
}

#[test]
fn ball_lens_matches_paraxial_focal_length() {
    let mut scene = Scene::new(1.).unwrap();
    scene.add_sphere([0.; 3], 1., 1.5).unwrap();
    let beam = scene.trace([-3., 0.0001, 0.], [1., 0., 0.], 2).unwrap();
    assert!(beam.escaped);
    assert_eq!(beam.hits.len(), 2);
    let p = beam.hits[1].point;
    let focus = p[0] - p[1] * beam.direction[0] / beam.direction[1];
    // Effective focal length of a uniform ball in air is nR / (2(n-1)).
    assert!((focus - 1.5).abs() < 1e-7, "focus = {focus}");
    near(
        beam.power + beam.hits.iter().map(|h| h.reflected_power).sum::<f64>(),
        1.,
    );
    near(beam.power, 0.96 * 0.96);
}

#[test]
fn equilateral_prism_matches_minimum_deviation() {
    let prism = Mesh::from_obj(
        "
v -0.5 0 -1
v 0.5 0 -1
v 0 0.8660254037844386 -1
v -0.5 0 1
v 0.5 0 1
v 0 0.8660254037844386 1
f 1 3 2
f 4 5 6
f 1 2 5 4
f 2 3 6 5
f 3 1 4 6
",
    )
    .unwrap();
    let mut scene = Scene::new(1.).unwrap();
    scene.add_mesh(prism, 1.5).unwrap();
    let theta = 0.75_f64.asin() - std::f64::consts::FRAC_PI_6;
    let (s, c) = theta.sin_cos();
    let beam = scene
        .trace([-0.25 - c, 3_f64.sqrt() / 4. - s, 0.2], [c, s, 0.], 4)
        .unwrap();
    assert!(beam.escaped);
    assert_eq!(beam.hits.len(), 2);
    near(beam.hits[0].point[0], -0.25);
    near(beam.hits[1].point[0], 0.25);
    near(beam.hits[0].outgoing[1], 0.);
    near(beam.direction[0], c);
    near(beam.direction[1], -s);
}

#[test]
fn nested_media_restore_the_outer_index_and_detect_escape() {
    let mut scene = Scene::new(1.).unwrap();
    scene.add_sphere([0.; 3], 1., 1.5).unwrap();
    scene.add_sphere([0.; 3], 2., 1.25).unwrap();
    let center = scene.trace([0.; 3], [0., 0., 1.], 2).unwrap();
    assert!(center.escaped);
    near(center.hits[0].reflectance, 1. / 121.);
    near(center.hits[1].reflectance, 1. / 81.);
    let through = scene.trace([0., 0., -4.], [0., 0., 1.], 4).unwrap();
    assert_eq!(through.hits.len(), 4);
    near(through.power, center.power.powi(2));
    assert!(!scene.trace([0.; 3], [0., 0., 1.], 0).unwrap().escaped);
    assert!(scene.trace([0., 0., 3.], [0., 0., 1.], 0).unwrap().escaped);
}

#[test]
fn open_mirror_reflects_from_either_side() {
    let plane = Mesh::new(
        vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let mut scene = Scene::new(1.).unwrap();
    assert!(scene.add_mesh(plane.clone(), 1.5).is_err());
    scene.add_mirror(plane);
    for z in [-1., 1.] {
        let beam = scene.trace([-1., 0., z], [1., 0., -z], 2).unwrap();
        assert!(beam.escaped && beam.hits[0].reflected);
        near(beam.direction[0], std::f64::consts::FRAC_1_SQRT_2);
        near(beam.direction[2], z * std::f64::consts::FRAC_1_SQRT_2);
        near(beam.power, 1.);
    }
}

#[test]
fn invalid_medium_and_degenerate_rays_are_errors() {
    let mut scene = Scene::new(1.).unwrap();
    let d = [1., 0., 0.];
    for x in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(scene.add_sphere([0.; 3], x, 1.5).is_err());
        assert!(scene.add_sphere([0.; 3], 1., x).is_err());
        assert!(interface(d, d, x, 1.).is_err());
        assert!(Scene::new(x).is_err());
    }
    assert!(scene.trace(d, [0.; 3], 1).is_err());
    assert!(interface(d, [f64::NAN; 3], 1., 1.).is_err());
}
