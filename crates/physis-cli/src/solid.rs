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
        // OBJ/STL deliberately keep using physis-sim Mesh loading rather
        // than physis-mesh::io::{read_obj, read_stl}: the fan below depends
        // on Mesh topology validation (finite vertices; degenerate,
        // duplicate, non-manifold or inconsistently wound triangles;
        // shell_count) and on its readers (weighted OBJ vertices divided
        // by w, strictly convex planar polygon triangulation, signed-zero
        // STL welding, strict ASCII facet structure). The physis-mesh
        // TriMesh readers fan-triangulate without planarity checks, ignore
        // OBJ weights and weld STL vertices by exact bits, so switching
        // would change geometry and node counts that the solid tests pin.
        let mesh = Mesh::load(path)?;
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
