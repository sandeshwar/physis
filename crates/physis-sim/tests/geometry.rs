use physis_discir::Grid3D;
use physis_sim::geometry::Mesh;

const CUBE: &str = r#"
o cube
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
vn 0 0 -1
f 1//1 4//1 3//1 2//1
f -4 -3 -2 -1 # relative indexing
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"#;

#[test]
fn obj_solid_to_region_matches_analytic_volume() {
    let cube = Mesh::from_obj(CUBE).unwrap();
    cube.validate_solid().unwrap();
    assert_eq!(cube.triangles().len(), 12);
    assert_eq!(cube.bounds(), ([0.; 3], [1.; 3]));
    for p in [
        [0.5; 3],
        [1.; 3],
        [0.; 3],
        [0.99, 0.01, 0.01],
        [0.4, 0.2, 1.],
        [0.5, 0., 0.],
    ] {
        assert!(cube.contains(p).unwrap());
    }
    assert!(!cube.contains([1.001, 0.5, 0.5]).unwrap());
    let grid = Grid3D::new(-0.5, -0.5, -0.5, 1.5, 1.5, 1.5, 16, 16, 16).unwrap();
    let cells = cube.rasterize(&grid).unwrap();
    assert_eq!(cells.count(), 8 * 8 * 8);
    assert_eq!(cells.volume(&grid), 1.);
    assert!(cells.contains(4, 4, 4) && !cells.contains(3, 4, 4));
}

#[test]
fn nested_shells_make_an_empty_cavity_even_on_diagonals() {
    let cube = Mesh::from_obj(CUBE).unwrap();
    let mut vertices = cube.vertices().to_vec();
    vertices.extend(cube.vertices().iter().map(|p| p.map(|c| 0.25 + 0.5 * c)));
    let mut faces = cube.triangles().to_vec();
    faces.extend(cube.triangles().iter().map(|f| f.map(|i| i + 8)));
    let shell = Mesh::new(vertices, faces).unwrap();
    assert!(!shell.contains([0.5; 3]).unwrap());
    assert!(shell.contains([0.1, 0.5, 0.5]).unwrap());
    let grid = Grid3D::new(0., 0., 0., 1., 1., 1., 16, 16, 16).unwrap();
    assert_eq!(shell.rasterize(&grid).unwrap().volume(&grid), 0.875);
}

#[test]
fn transformed_hits_are_nearest_and_report_physical_distances() {
    let cube = Mesh::from_obj(CUBE).unwrap();
    let moved = cube
        .transformed([[0., -2., 0.], [-1., 0., 0.], [0., 0., 3.]], [2., 2., 1.])
        .unwrap();
    assert_eq!(moved.bounds(), ([0., 1., 1.], [2., 2., 4.]));
    let hit = moved.ray_hit([1., 1.5, 8.], [0., 0., -2.]).unwrap();
    assert_eq!(hit.distance, 4.);
    assert_eq!(hit.normal, [0., 0., 1.]);
    assert_eq!(hit.point, [1., 1.5, 4.]);
    // Starting on the top face should find the opposite face without re-hitting it.
    assert_eq!(
        moved.ray_hit(hit.point, [0., 0., -1.]).unwrap().distance,
        3.
    );
    assert!(moved.ray_hit(hit.point, hit.normal).is_none());
    assert!(moved.ray_hit([0.; 3], [1., 0., 0.]).is_none());
    let near = moved.closest_point([1., 3., 4.]).unwrap();
    assert_eq!(near.point, [1., 2., 4.]);
    assert_eq!(near.distance, 1.);
    assert_eq!(
        moved.closest_point([3., 4., 5.]).unwrap().point,
        [2., 2., 4.]
    );
    assert_eq!(
        moved.closest_point([1., 3., 2.]).unwrap().point,
        [1., 2., 2.]
    );
    assert!(moved.transformed([[0.; 3]; 3], [0.; 3]).is_err());
}

#[test]
fn stl_encodings_weld_shared_indices_and_ignore_header_magic() {
    let cube = Mesh::from_obj(CUBE).unwrap();
    let mut ascii = String::from("solid cube\n");
    let mut binary = vec![0_u8; 80];
    binary[..5].copy_from_slice(b"solid");
    binary.extend(12u32.to_le_bytes());
    for f in cube.triangles() {
        ascii.push_str("facet normal 0 0 0\nouter loop\n");
        binary.extend([0u8; 12]);
        for &i in f {
            let [x, y, z] = cube.vertices()[i];
            ascii.push_str(&format!("vertex {x} {y} {z}\n"));
            for v in [x, y, z] {
                binary.extend((v as f32).to_le_bytes());
            }
        }
        ascii.push_str("endloop\nendfacet\n");
        binary.extend([0u8; 2]);
    }
    assert!(Mesh::from_stl(ascii.as_bytes()).is_err());
    ascii.push_str("endsolid cube\n");
    for data in [ascii.as_bytes(), &binary] {
        let m = Mesh::from_stl(data).unwrap();
        m.validate_solid().unwrap();
        assert_eq!(m.vertices().len(), 8);
        assert!(m.contains([0.5; 3]).unwrap());
    }
    binary.pop();
    assert!(Mesh::from_stl(&binary).is_err());
    binary[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Mesh::from_stl(&binary).is_err());
}

#[test]
fn open_nonmanifold_and_reversed_faces_are_not_solids() {
    let cube = Mesh::from_obj(CUBE).unwrap();
    let mut faces = cube.triangles().to_vec();
    let mut bad = faces[0];
    bad.swap(0, 1);
    faces[0] = bad;
    let reversed = Mesh::new(cube.vertices().to_vec(), faces).unwrap();
    assert!(reversed.validate_solid().is_err());
    let open = Mesh::new(cube.vertices().to_vec(), vec![bad]).unwrap();
    assert!(open.contains([0.; 3]).is_err());
    assert!(open.closest_point([0.; 3]).is_some());
    let mut pinched = cube.vertices().to_vec();
    pinched.extend_from_slice(&[[-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]);
    let mut triangles = cube.triangles().to_vec();
    triangles.extend([[0, 8, 9], [0, 9, 10], [0, 10, 8], [8, 10, 9]]);
    assert!(
        Mesh::new(pinched, triangles)
            .unwrap()
            .validate_solid()
            .is_err()
    );
}

#[test]
fn bad_references_nonplanar_and_concave_faces_are_rejected() {
    for f in [
        "f 1 2 3 5",
        "f 1 3 2 4",
        "f 0 1 2",
        "f 1 2 1",
        "f 1 1 1",
        "f 1 2 9",
        "v NaN 0 0",
        "f 1 2 -9",
        "f 1// 2 3",
        "v 0.5 0.2 0\nf 1 2 3 9 4",
    ] {
        assert!(Mesh::from_obj(&format!("{CUBE}\n{f}")).is_err(), "{f}");
    }
    let cube = Mesh::from_obj(CUBE).unwrap();
    assert!(cube.closest_point([f64::NAN; 3]).is_none());
    assert!(cube.contains([f64::INFINITY; 3]).is_err());
    assert!(cube.ray_hit([0.; 3], [0.; 3]).is_none());
}

#[test]
fn every_connected_shell_must_enclose_a_volume() {
    // A collapsed tetrahedron still has four triangles with nonzero area
    // and two oppositely wound incident triangles per edge.
    let flat =
        "v 2 0 0\nv 3 0 0\nv 2 1 0\nv 3 1 0\nf -4 -2 -3\nf -4 -3 -1\nf -4 -1 -2\nf -3 -2 -1\n";
    let mesh = Mesh::from_obj(&format!("{CUBE}{flat}")).unwrap();
    assert!(mesh.validate_solid().is_err());
    let mut geometry = Mesh::from_obj(CUBE).unwrap();
    geometry = geometry
        .transformed([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]], [1e9, 1e8, -1e9])
        .unwrap();
    geometry.validate_solid().unwrap();
}
