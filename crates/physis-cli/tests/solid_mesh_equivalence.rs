//! Equivalence pin for the solid OBJ/STL migration onto physis-mesh::io.
//!
//! Every expectation below was recorded from the legacy physis-sim
//! Mesh::load path before solid switched to physis_mesh::io::{read_obj,
//! read_stl} + Mesh::new: volumes are analytic (bar 1.2x0.6x0.2 = 0.144,
//! prism cross-section 1.5 m^2 x 1 m deep = 1.5, cross seven 0.4 m cubes
//! = 0.448, cube 0.5^3 = 0.125) and node/tetrahedron counts follow from
//! the fan (surface vertices + 1 centre node, one tet per triangle). The
//! rejection cases pin the legacy reader decisions that must survive the
//! move: OBJ vertex weights must be finite and nonzero, OBJ polygons must
//! be planar and strictly convex, STL facet normals must be finite
//! (ASCII and binary), and a degenerate binary triangle is rejected by
//! Mesh validation. Signed-zero STL corners (-0.0 vs 0.0 spellings of one
//! corner) weld to one node, as the legacy reader welded them.
//!
//! Invocation follows tests/solid.rs: the physis binary, run from the
//! workspace root, with --refine 0 so counts are the unrefined fan.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

const BIG_BOX_PHYS: &str = "domain Block : Volume3D<m> [box: (-2..2, -2..2, -2..2), boundary: no_flux]\n\nfield temp : Scalar<K> @Cell over Block = 300<K> + 20<K/m> * x[0]\n\nlaw Heat() over Block {\n    \u{2202}temp/\u{2202}t == \u{2207} \u{00b7} (0.02<m\u{00b2}/s> * \u{2207}temp) + 2<K/s>\n}\n\nsolve Warm for 0.1<s> {\n    max_dt : 10<ms>\n}\n";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "physis-solid-equiv-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn solid(phys: &Path, mesh: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .current_dir(workspace())
        .args([
            "solid",
            phys.to_str().unwrap(),
            mesh.to_str().unwrap(),
            "--refine",
            "0",
        ])
        .output()
        .unwrap()
}

fn field_f64(stdout: &str, key: &str) -> f64 {
    stdout
        .split_once(key)
        .unwrap_or_else(|| panic!("missing {key} in {stdout}"))
        .1
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn field_usize(stdout: &str, key: &str) -> usize {
    stdout
        .split_once(key)
        .unwrap_or_else(|| panic!("missing {key} in {stdout}"))
        .1
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

/// Legacy expectation for an accepted fixture: exact fan node/tet counts
/// (recorded pre-migration) and the analytic volume.
fn assert_accepted(out: &Output, volume: f64, nodes: usize, tetrahedra: usize) {
    assert!(
        out.status.success(),
        "solid unexpectedly failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout.clone()).unwrap();
    assert!(
        (field_f64(&text, "\"volume_m3\":") - volume).abs() < 1e-12,
        "{text}"
    );
    assert_eq!(field_usize(&text, "\"nodes\":"), nodes, "{text}");
    assert_eq!(field_usize(&text, "\"tetrahedra\":"), tetrahedra, "{text}");
}

/// Legacy expectation for a rejected fixture: exit 2 from the solid
/// command and (when given) the legacy error substring.
fn assert_rejected(out: &Output, needle: &str) {
    assert!(!out.status.success(), "solid unexpectedly accepted");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains(needle), "expected {needle:?} in {stderr}");
}

fn example_phys() -> PathBuf {
    workspace().join("examples/equations/mesh_heat.phys")
}

fn example_mesh(name: &str) -> PathBuf {
    workspace().join("examples/simulation").join(name)
}

/// bar.obj with every vertex coordinate doubled and a homogeneous
/// weight of 2, so the divided geometry (and volume/counts) is the bar's.
fn weighted_bar() -> String {
    let bar = fs::read_to_string(example_mesh("bar.obj")).unwrap();
    bar.lines()
        .map(|line| match line.strip_prefix("v ") {
            Some(coords) => {
                let scaled: Vec<String> = coords
                    .split_whitespace()
                    .map(|c| (c.parse::<f64>().unwrap() * 2.0).to_string())
                    .collect();
                format!("v {} 2", scaled.join(" "))
            }
            None => line.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// Unit cube scaled to [0, 0.5]^3 (fits the mesh_heat declared box),
// outward-oriented triangles with their outward normals.
const CUBE_VERTS: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.5],
    [0.0, 0.5, 0.5],
];
const CUBE_TRIS: [([usize; 3], [f64; 3]); 12] = [
    ([0, 2, 1], [0.0, 0.0, -1.0]),
    ([0, 3, 2], [0.0, 0.0, -1.0]),
    ([4, 5, 6], [0.0, 0.0, 1.0]),
    ([4, 6, 7], [0.0, 0.0, 1.0]),
    ([0, 1, 5], [0.0, -1.0, 0.0]),
    ([0, 5, 4], [0.0, -1.0, 0.0]),
    ([3, 7, 6], [0.0, 1.0, 0.0]),
    ([3, 6, 2], [0.0, 1.0, 0.0]),
    ([0, 4, 7], [-1.0, 0.0, 0.0]),
    ([0, 7, 3], [-1.0, 0.0, 0.0]),
    ([1, 2, 6], [1.0, 0.0, 0.0]),
    ([1, 6, 5], [1.0, 0.0, 0.0]),
];

fn ascii_cube(signed_zero: bool, nan_normal: bool) -> String {
    let coord = |x: f64, facet: usize| {
        if signed_zero && facet >= 1 && x == 0.0 {
            "-0.0".to_string()
        } else {
            x.to_string()
        }
    };
    let mut out = String::from("solid cube\n");
    for (facet, (tri, normal)) in CUBE_TRIS.iter().enumerate() {
        let normal_text = if nan_normal && facet == 0 {
            "nan 0 -1".to_string()
        } else {
            normal
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        };
        out += &format!("  facet normal {normal_text}\n    outer loop\n");
        for &vertex in tri {
            let p = CUBE_VERTS[vertex].map(|x| coord(x, facet));
            out += &format!("      vertex {} {} {}\n", p[0], p[1], p[2]);
        }
        out += "    endloop\n  endfacet\n";
    }
    out += "endsolid cube\n";
    out
}

fn binary_cube(degenerate: bool, nan_normal: bool) -> Vec<u8> {
    let mut tris: Vec<([usize; 3], [f64; 3])> = CUBE_TRIS.to_vec();
    if degenerate {
        tris[0].0 = [0, 0, 2];
    }
    let mut bytes = vec![0u8; 80];
    bytes.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (index, (tri, normal)) in tris.iter().enumerate() {
        let mut normal = *normal;
        if nan_normal && index == 0 {
            // Stored through the f32 cast below, so this is a NaN record.
            normal[0] = f64::from(f32::NAN);
        }
        for value in normal
            .iter()
            .chain(tri.iter().flat_map(|&v| CUBE_VERTS[v].iter()))
        {
            bytes.extend_from_slice(&(*value as f32).to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes
}

#[test]
fn obj_fixtures_match_legacy_volumes_and_counts() {
    let dir = TempDir::new("obj-ok");
    let phys = example_phys();
    // bar: 1.2 x 0.6 x 0.2 = 0.144 m^3; 8 vertices + fan centre, 12 tris.
    assert_accepted(&solid(&phys, &example_mesh("bar.obj")), 0.144, 9, 12);
    // cross: seven joined 0.4 m cubes = 0.448 m^3 (pinned in tests/solid.rs
    // as well); 32 vertices + centre, 30 quad faces fanned to 60 tris.
    assert_accepted(&solid(&phys, &example_mesh("cross.obj")), 0.448, 33, 60);
    // Weighted vertices (coordinates doubled, w = 2) divide back to the bar.
    let weighted = dir.write("weighted_bar.obj", weighted_bar());
    assert_accepted(&solid(&phys, &weighted), 0.144, 9, 12);
}

#[test]
fn prism_obj_matches_legacy_volume_with_declared_box_covering_it() {
    let dir = TempDir::new("prism");
    // mesh_heat.phys declares a +-0.8 m box and prism spans +-1 m, so the
    // legacy path parses the prism and the solver rejects its nodes. Pin
    // both halves: rejection at the declared box with the stock module,
    // and the analytic volume 1.5 m^2 x 1 m with a covering box.
    assert_rejected(
        &solid(&example_phys(), &example_mesh("prism.obj")),
        "outside the declared box",
    );
    let phys = dir.write("mesh_heat_big.phys", BIG_BOX_PHYS);
    assert_accepted(&solid(&phys, &example_mesh("prism.obj")), 1.5, 7, 8);
}

#[test]
fn obj_rejections_match_legacy_reader() {
    let dir = TempDir::new("obj-bad");
    let phys = example_phys();
    // Zero homogeneous weight: legacy rejected "expected x y z and
    // optional nonzero weight"; read_obj now rejects it as InvalidInput.
    let zero_weight = dir.write(
        "zero_weight.obj",
        weighted_bar().replacen(" 2\n", " 0\n", 1),
    );
    assert_rejected(&solid(&phys, &zero_weight), "weight");
    // One lifted cube corner makes the top (and side) quads non-planar.
    let nonplanar = dir.write(
        "nonplanar.obj",
        concat!(
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1.3\nv 0 1 1\n",
            "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
        ),
    );
    assert_rejected(&solid(&phys, &nonplanar), "non-planar face");
    // Prism over a concave (dart) quadrilateral cross-section: the end
    // faces are planar but not strictly convex, so the legacy fan refused.
    let concave = dir.write(
        "concave.obj",
        concat!(
            "v -0.2 -0.2 0\nv 0.2 -0.2 0\nv 0 -0.12 0\nv -0.2 0.2 0\n",
            "v -0.2 -0.2 0.5\nv 0.2 -0.2 0.5\nv 0 -0.12 0.5\nv -0.2 0.2 0.5\n",
            "f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
        ),
    );
    assert_rejected(&solid(&phys, &concave), "strictly convex face");
}

#[test]
fn stl_fixtures_match_legacy_volumes_and_counts() {
    let dir = TempDir::new("stl-ok");
    let phys = example_phys();
    // 0.5^3 cube: 8 welded vertices + fan centre, 12 triangles.
    let ascii = dir.write("cube_ascii.stl", ascii_cube(false, false));
    assert_accepted(&solid(&phys, &ascii), 0.125, 9, 12);
    // The same corners spelled -0.0 in later facets weld to the same
    // nodes (legacy signed-zero welding), so counts/volume are identical.
    let signed_zero = dir.write("cube_ascii_signedzero.stl", ascii_cube(true, false));
    assert_accepted(&solid(&phys, &signed_zero), 0.125, 9, 12);
    let binary = dir.write("cube_binary.stl", binary_cube(false, false));
    assert_accepted(&solid(&phys, &binary), 0.125, 9, 12);
}

#[test]
fn stl_rejections_match_legacy_reader() {
    let dir = TempDir::new("stl-bad");
    let phys = example_phys();
    // Legacy rejected a NaN facet normal ("expected finite coordinates"
    // for ASCII, "non-finite STL normal" for binary); read_stl now
    // carries both finite-normal checks.
    let nan_ascii = dir.write("cube_ascii_nan.stl", ascii_cube(false, true));
    assert_rejected(&solid(&phys, &nan_ascii), "non-finite");
    let nan_binary = dir.write("cube_binary_nan.stl", binary_cube(false, true));
    assert_rejected(&solid(&phys, &nan_binary), "non-finite normal");
    // A repeated vertex makes the first binary triangle degenerate,
    // which Mesh::new rejects exactly as the legacy path did.
    let degenerate = dir.write("cube_binary_degenerate.stl", binary_cube(true, false));
    assert_rejected(&solid(&phys, &degenerate), "degenerate triangle");
}
