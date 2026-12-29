//! Conforming heat solve. The volume mesh replaces Cartesian grid sampling.
use crate::{Program, checked_config, lower::Config};
use physis_sim::geometry::Mesh;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

type Point = [f64; 3];
const MAX_TETS: usize = 2_000_000;

#[derive(Debug, clap::Args)]
pub(super) struct Args {
    /// Module with one 3D, insulated, constant-coefficient scalar diffusion law
    file: PathBuf,
    /// Gmsh 2.2/4.1 ASCII tetrahedra, or star-shaped OBJ/STL in metres
    mesh: PathBuf,
    /// Split every tetrahedron into eight children per round
    #[arg(long, default_value_t = 0)]
    refine: u8,
    /// Create a new file of nodal coordinates, field values and volume weights
    #[arg(long)]
    csv: Option<PathBuf>,
}

impl Args {
    pub fn run(&self) -> u8 {
        let program = match checked_config(&self.file, Some(2), false, None) {
            Ok(p) => p,
            Err(code) => return code,
        };
        if let Err(e) = self.solve(program) {
            eprintln!("error: solid: {e}");
            return 2;
        }
        0
    }
    fn solve(&self, program: Program) -> Result<(), String> {
        let Program::Solver(config) = program else {
            return Err("expected a 3D equation module".into());
        };
        let Config::Equations(eq) = *config else {
            return Err("expected a 3D equation module".into());
        };
        let mut mesh = Volume::load(&self.mesh)?;
        for _ in 0..self.refine {
            mesh.refine()?;
        }
        let s = physis_equations::run_tetrahedral(&eq.program, &mesh.nodes, &mesh.cells)?;
        if let Some(path) = &self.csv {
            let file = File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut out = BufWriter::new(file);
            let mut write_csv = || -> std::io::Result<()> {
                writeln!(out, "x_m,y_m,z_m,value_si,volume_m3")?;
                for (([x, y, z], v), m) in mesh.nodes.iter().zip(&s.values).zip(&s.volumes) {
                    writeln!(out, "{x},{y},{z},{v},{m}")?;
                }
                out.flush()
            };
            write_csv().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        println!(
            "{{\"solver\":\"P1 tetrahedral RK2\",\"nodes\":{},\"tetrahedra\":{},\"volume_m3\":{},\"steps\":{},\"seconds\":{},\"max_courant\":{},\"initial_integral_si\":{},\"integral_si\":{},\"mean_si\":{}}}",
            mesh.nodes.len(),
            mesh.cells.len(),
            s.volume,
            s.steps,
            eq.program.duration(),
            s.max_courant,
            s.initial_integral,
            s.integral,
            s.integral / s.volume
        );
        Ok(())
    }
}

struct Volume {
    nodes: Vec<Point>,
    cells: Vec<[usize; 4]>,
}

impl Volume {
    fn load(path: &Path) -> Result<Self, String> {
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("msh"))
        {
            return Self::gmsh(&fs::read_to_string(path).map_err(|e| e.to_string())?);
        }
        // OBJ/STL surfaces are parsed by physis-mesh::io and validated by
        // physis-sim Mesh (see load_surface_mesh): Mesh::new plus the
        // shell_count/star-shaped checks here apply the same validation
        // the former Mesh::load path applied.
        let mesh = load_surface_mesh(path)?;
        if mesh.shell_count()? != 1 {
            return Err("surface fan requires exactly one closed shell; supply a tetrahedral .msh for holes or separate solids".into());
        }
        if mesh.triangles().len() > MAX_TETS {
            return Err("too many mesh faces".into());
        }
        let mut nodes = mesh.vertices().to_vec();
        let center = nodes.len();
        let c: Point = std::array::from_fn(|k| nodes.iter().map(|p| p[k] / center as f64).sum());
        let mut sign = None;
        let mut cells = Vec::with_capacity(mesh.triangles().len());
        for &[i, j, k] in mesh.triangles() {
            let [a, b, d] =
                [i, j, k].map(|n| std::array::from_fn::<_, 3, _>(|q| nodes[n][q] - c[q]));
            let det = a[0] * (b[1] * d[2] - b[2] * d[1])
                + a[1] * (b[2] * d[0] - b[0] * d[2])
                + a[2] * (b[0] * d[1] - b[1] * d[0]);
            if det == 0. || *sign.get_or_insert(det > 0.) != (det > 0.) {
                return Err("surface must be star-shaped about its vertex mean; supply a tetrahedral .msh file".into());
            }
            cells.push([center, i, j, k]);
        }
        nodes.push(c);
        Ok(Self { nodes, cells })
    }

    fn gmsh(text: &str) -> Result<Self, String> {
        // Gmsh volumes are parsed by physis-mesh: 2.2 via read_gmsh and
        // 4.1 ASCII via read_gmsh41, routed by read_gmsh_any. The former
        // in-file 2.2 parser also tolerated line/triangle elements
        // (types 1/2) as ignored boundaries; read_gmsh_any rejects them
        // as UnsupportedFormat naming the type.
        let mesh = physis_mesh::io::read_gmsh_any(text)
            .map_err(|e| format!("expected a Gmsh 2.2/4.1 ASCII tetrahedral mesh: {e}"))?;
        if mesh.tets.len() > MAX_TETS {
            return Err("too many tetrahedra".into());
        }
        Ok(Self {
            nodes: mesh.nodes,
            cells: mesh.tets,
        })
    }

    fn refine(&mut self) -> Result<(), String> {
        if self.cells.len() > MAX_TETS / 8 {
            return Err("refinement exceeds two million tetrahedra".into());
        }
        let mut children = Vec::with_capacity(self.cells.len() * 8);
        let mut map = HashMap::new();
        for &[a, b, c, d] in &self.cells {
            let mut mid = |i: usize, j: usize| {
                *map.entry((i.min(j), i.max(j))).or_insert_with(|| {
                    let p =
                        std::array::from_fn(|k| 0.5 * self.nodes[i][k] + 0.5 * self.nodes[j][k]);
                    self.nodes.push(p);
                    self.nodes.len() - 1
                })
            };
            let [e, f, g, h, i, j] = [
                mid(a, b),
                mid(a, c),
                mid(a, d),
                mid(b, c),
                mid(b, d),
                mid(c, d),
            ];
            children.extend([[a, e, f, g], [b, e, h, i], [c, f, h, j], [d, g, i, j]]);
            // Split the interior octahedron on its shortest diagonal.
            let choices = [
                (e, j, [f, g, i, h]),
                (f, i, [e, g, j, h]),
                (g, h, [e, f, j, i]),
            ];
            let length = |&(s, t, _): &(usize, usize, [usize; 4])| {
                (0..3)
                    .map(|k| (self.nodes[s][k] - self.nodes[t][k]).powi(2))
                    .sum::<f64>()
            };
            let (s, t, ring) = choices
                .into_iter()
                .min_by(|a, b| length(a).total_cmp(&length(b)))
                .unwrap();
            for k in 0..4 {
                children.push([s, t, ring[k], ring[(k + 1) % 4]]);
            }
        }
        self.cells = children;
        Ok(())
    }
}

/// Parse an OBJ/STL surface with physis-mesh::io and build the validated
/// physis-sim Mesh the fan above consumes.
///
/// Mesh::new supplies the validation the legacy Mesh::load path applied
/// after reading: finite vertices, no degenerate triangles (the topology
/// checks - duplicate, non-manifold or inconsistently wound triangles -
/// run in shell_count). Format-level legacy strictness that a bare
/// TriMesh cannot express lives in the shared readers: weighted OBJ
/// vertices are divided by w in read_obj, and read_stl welds signed zero
/// and rejects non-finite facet normals (ASCII and binary). The one
/// legacy OBJ rule that needs the pre-triangulation polygon grouping is
/// re-applied by validate_obj_faces: faces with more than three vertices
/// must be planar and strictly convex, as the legacy fan required.
fn load_surface_mesh(path: &Path) -> Result<Mesh, String> {
    let extension = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let tri = match extension.as_str() {
        "obj" => {
            let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
            let tri = physis_mesh::io::read_obj(&text).map_err(|e| e.to_string())?;
            validate_obj_faces(&text, &tri.nodes)?;
            tri
        }
        "stl" => {
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            physis_mesh::io::read_stl(&bytes).map_err(|e| e.to_string())?
        }
        _ => return Err("expected an .obj or .stl mesh".into()),
    };
    Mesh::new(tri.nodes, tri.tris)
}

/// Re-apply the legacy physis-sim OBJ reader restrictions that must hold
/// before fan triangulation but that the shared TriMesh reader does not
/// express: only v/f/vt/vn/g/o/s/mtllib/usemtl directives, face tokens
/// whose slash parts are empty or nonzero indices, and - for faces with
/// more than three vertices - planarity and strict convexity of the
/// polygon. read_obj has already resolved and bounds-checked every
/// index, so resolution here only recovers the original polygon grouping
/// (against the weight-divided nodes) for the planarity/convexity check;
/// error strings match the legacy reader.
fn validate_obj_faces(text: &str, nodes: &[Point]) -> Result<(), String> {
    let mut vertex_count = 0usize;
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or_default();
        let mut words = line.split_whitespace();
        let Some(kind) = words.next() else {
            continue;
        };
        let fail = |msg: &str| format!("OBJ line {}: {msg}", line_no + 1);
        match kind {
            "v" => vertex_count += 1,
            "vt" | "vn" | "g" | "o" | "s" | "mtllib" | "usemtl" => {}
            "f" => {
                let mut face = Vec::new();
                for token in words {
                    let mut parts = token.split('/');
                    let first = parts.next().unwrap_or_default();
                    let rest: Vec<&str> = parts.collect();
                    if rest.len() > 2
                        || rest.last() == Some(&"")
                        || rest
                            .iter()
                            .any(|x| !x.is_empty() && x.parse::<isize>().unwrap_or(0) == 0)
                    {
                        return Err(fail("invalid face reference"));
                    }
                    let raw: i64 = first.parse().map_err(|_| fail("invalid vertex index"))?;
                    let index = if raw < 0 {
                        vertex_count.checked_sub(raw.unsigned_abs() as usize)
                    } else if raw > 0 {
                        (raw as usize).checked_sub(1)
                    } else {
                        None
                    };
                    let Some(index) = index.filter(|&i| i < vertex_count) else {
                        return Err(fail("vertex index out of range"));
                    };
                    face.push(index);
                }
                if face.len() < 3 {
                    return Err(fail("a face needs three or more vertices"));
                }
                if face.len() > 3 {
                    validate_obj_polygon(nodes, &face).map_err(&fail)?;
                }
            }
            other => return Err(fail(&format!("unsupported OBJ directive {other}"))),
        }
    }
    Ok(())
}

/// The legacy triangulate() polygon gate: the normal through the first
/// three corners must be non-degenerate, every corner must lie in that
/// plane, and every other corner must lie strictly inside each edge.
fn validate_obj_polygon(nodes: &[Point], face: &[usize]) -> Result<(), &'static str> {
    let a = nodes[face[0]];
    let normal =
        unit(cross(sub(nodes[face[1]], a), sub(nodes[face[2]], a))).ok_or("degenerate face")?;
    let span = face
        .iter()
        .map(|&i| norm(sub(nodes[i], a)))
        .fold(0., f64::max);
    for (i, &idx) in face.iter().enumerate() {
        let b = nodes[idx];
        if dot(normal, sub(b, a)).abs() > 1e-10 * span {
            return Err("non-planar face, triangulate before export");
        }
        let next = (i + 1) % face.len();
        let e = sub(nodes[face[next]], b);
        for (j, &vertex) in face.iter().enumerate() {
            if i != j && j != next && dot(cross(e, sub(nodes[vertex], b)), normal) <= 0. {
                return Err("expected strictly convex face, triangulate before export");
            }
        }
    }
    Ok(())
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(v: Point) -> f64 {
    dot(v, v).sqrt()
}
fn unit(v: Point) -> Option<Point> {
    let scale = v.into_iter().map(f64::abs).fold(0., f64::max);
    if v.iter().any(|x| !x.is_finite()) || scale == 0. {
        return None;
    }
    let scaled = v.map(|x| x / scale);
    let length = norm(scaled);
    Some(scaled.map(|x| x / length))
}
