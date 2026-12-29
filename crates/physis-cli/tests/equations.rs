//! Public behavior of compile, run, and the standard exporters.
use physis_io::{Pvd, read_vti};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "physis-equations-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/equations")
        .join(name)
}

fn invoke(command: &str, path: &Path, flags: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physis"))
        .arg(command)
        .arg(path)
        .args(flags)
        .output()
        .unwrap()
}

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn compile_explains_operators_and_inputs_without_solving() {
    let body = success(invoke(
        "compile",
        &example("exchange_2d.phys"),
        &["--grid", "8"],
    ));
    for needle in [
        "SSP-RK2",
        "[8, 8]",
        "boundary periodic",
        "d/dt(a)",
        "conservative advection",
        "diffusion",
        "source:",
        "d/dt(b)",
        "(a - b)",
    ] {
        assert!(body.contains(needle), "{body}");
    }
    assert!(!body.contains("steps:"));
    let heat = success(invoke("compile", &example("heat_3d.phys"), &[]));
    assert!(heat.contains("div(2 * grad(temp))"), "{heat}");
    assert!(!heat.contains("source:"), "{heat}");
}

#[test]
fn selected_field_is_exported_to_vti_png_and_time_series() {
    let dir = Directory::new();
    let vti = dir.0.join("result.vti");
    let png = dir.0.join("plot.png");
    let series = dir.0.join("samples");
    let body = success(invoke(
        "run",
        &example("exchange_2d.phys"),
        &[
            "--grid",
            "8",
            "--steps",
            "4",
            "--field",
            "b",
            "--json",
            "--vti",
            vti.to_str().unwrap(),
            "--png",
            png.to_str().unwrap(),
            "--pvd",
            series.to_str().unwrap(),
            "--pvd-every",
            "2",
        ],
    ));
    for key in [
        "\"steps\": 4",
        "\"simulated_seconds\": 0.02",
        "\"output_field\": \"b\"",
        "\"a\": {",
        "\"b\": {",
        "\"boundary\": \"periodic\"",
    ] {
        assert!(body.contains(key), "{body}");
    }
    assert!(!body.contains("energy_drift"));
    let image = read_vti(vti).unwrap();
    assert_eq!(image.name, "b");
    assert_eq!(image.extent, [8, 8, 1]);
    assert_eq!(image.origin, [0.0625, 0.0625, 0.]);
    assert!(image.values.iter().all(|v| *v > 0. && *v < 0.04));
    assert!(fs::read(png).unwrap().starts_with(b"\x89PNG"));
    let samples = Pvd::read(series.join("series.pvd")).unwrap();
    assert_eq!(samples.frames().len(), 2);
    assert_eq!(samples.frames()[0].time, 0.01);
    assert_eq!(samples.frames()[1].time, 0.02);
    assert_eq!(
        read_vti(series.join(&samples.frames()[1].file)).unwrap(),
        image
    );
}

#[test]
fn heat_exports_first_evolved_field_with_correct_3d_layout() {
    let dir = Directory::new();
    let vti = dir.0.join("heat.vti");
    let body = success(invoke(
        "run",
        &example("heat_3d.phys"),
        &[
            "--steps",
            "0",
            "--grid",
            "4",
            "--vti",
            vti.to_str().unwrap(),
        ],
    ));
    assert!(body.contains("temp (SI)") && body.contains("steps: 0"));
    let image = read_vti(vti).unwrap();
    assert_eq!(image.name, "temp");
    assert_eq!(image.extent, [4; 3]);
    assert_eq!(image.origin, [0.125; 3]);
    let expected = 300. + 10. * (std::f64::consts::PI / 8.).cos();
    assert!((image.values[15] - expected).abs() < 1e-12);
    assert!((image.values[48] + expected - 600.).abs() < 1e-12);
}

#[test]
fn invalid_flags_do_not_trigger_an_unrelated_solver_or_create_outputs() {
    let dir = Directory::new();
    let file = dir.0.join("bad.vti");
    for (flags, status) in [
        (
            vec!["--field", "absent", "--vti", file.to_str().unwrap()],
            2,
        ),
        (vec!["--backend", "gpu", "--vti", file.to_str().unwrap()], 3),
        (vec!["--tiles", "2", "2"], 2),
        (vec!["--amr"], 2),
        (vec!["--spatial"], 2),
        (vec!["--grid", "0"], 2),
    ] {
        let out = invoke("run", &example("exchange_2d.phys"), &flags);
        assert_eq!(out.status.code(), Some(status), "{flags:?} {out:?}");
        assert!(out.stdout.is_empty());
        assert!(!file.exists());
    }
}

#[test]
fn unsupported_equations_have_a_source_location_and_no_partial_output() {
    let dir = Directory::new();
    let file = dir.0.join("bad.phys");
    let source = "domain P : Volume2D<m> [box: (0..1, 0..1)]\nfield f : Scalar<1> @Cell over P = 0\nlaw Constraint over P {\n    f == 1\n}\nsolve Evol for 1<s> {}";
    fs::write(&file, source).unwrap();
    success(invoke("check", &file, &[]));
    for cmd in ["compile", "run"] {
        let out = invoke(cmd, &file, &[]);
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(2), "{stderr}");
        assert!(
            stderr.contains("bad.phys:6:1: error:")
                && stderr.contains("equations: expected a law with a first-order time derivative"),
            "{stderr}"
        );
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn shipped_equation_examples_format_and_execute() {
    for name in [
        "exchange_2d.phys",
        "heat_3d.phys",
        "oscillator.phys",
        "scroll_wave_3d.phys",
        "gpu_heat.phys",
        "stiff_exchange.phys",
        "annulus.phys",
        "gpu_shell.phys",
        "mesh_heat.phys",
    ] {
        let path = example(name);
        let formatted = success(invoke("fmt", &path, &[]));
        let original = fs::read_to_string(&path).unwrap();
        assert_eq!(
            physis_syntax::parse(&original).unwrap(),
            physis_syntax::parse(&formatted).unwrap()
        );
        let body = success(invoke("run", &path, &["--grid", "4", "--backend", "cpu"]));
        assert!(body.contains("compiled finite volume"), "{body}");
    }
}

#[test]
fn compiled_gpu_diffusion_matches_cpu_with_clipped_step_and_exports() {
    let dir = Directory::new();
    for (case, grid, steps) in [
        ("periodic", "11", "100"),
        ("no_flux", "8", "4"),
        ("shell", "13", "100"),
    ] {
        let path = dir.0.join(format!("{case}.phys"));
        let source = fs::read_to_string(example("gpu_heat.phys"))
            .unwrap()
            .replace("periodic", case);
        let source = if case == "shell" {
            fs::read_to_string(example("gpu_shell.phys")).unwrap()
        } else if case == "no_flux" {
            source
                .replace("Volume3D", "Volume2D")
                .replace("(0..1, 0..1, 0..1)", "(0..1, 0..1)")
                .replace("x[2]", "x[1]")
        } else {
            source
        };
        fs::write(&path, source).unwrap();
        let image = |backend: &str| dir.0.join(format!("{case}-{backend}.vti"));
        let series = |backend: &str| dir.0.join(format!("{case}-{backend}"));
        let run_case = |backend: &str| {
            invoke(
                "run",
                &path,
                &[
                    "--backend",
                    backend,
                    "--json",
                    "--grid",
                    grid,
                    "--steps",
                    steps,
                    "--vti",
                    image(backend).to_str().unwrap(),
                    "--pvd",
                    series(backend).to_str().unwrap(),
                    "--pvd-every",
                    "2",
                ],
            )
        };
        let gpu = run_case("gpu");
        if gpu.status.code() == Some(3) {
            assert!(
                String::from_utf8_lossy(&gpu.stderr).contains("no usable GPU adapter"),
                "{:?}",
                gpu.stderr
            );
            return;
        }
        let report = success(gpu);
        assert!(report.contains("\"backend\": \"gpu ("), "{report}");
        success(run_case("cpu"));
        let compare = |gpu: &Path, cpu: &Path| {
            let g = read_vti(gpu).unwrap();
            let c = read_vti(cpu).unwrap();
            assert_eq!(g.extent, c.extent);
            for (i, (&x, &y)) in g.values.iter().zip(&c.values).enumerate() {
                assert!((x - y).abs() < 1e-8, "{case} cell {i} {x} vs {y}");
            }
        };
        compare(&image("gpu"), &image("cpu"));
        let g = Pvd::read(series("gpu").join("series.pvd")).unwrap();
        let c = Pvd::read(series("cpu").join("series.pvd")).unwrap();
        assert_eq!(g.frames().len(), c.frames().len());
        assert!(!g.frames().is_empty());
        for (a, b) in g.frames().iter().zip(c.frames()) {
            assert!((a.time - b.time).abs() < 1e-14);
            compare(&series("gpu").join(&a.file), &series("cpu").join(&b.file));
        }
    }
}

#[test]
fn gpu_mixture_advances_coupled_components_and_exports_selected_series() {
    let dir = Directory::new();
    let path = example("gpu_mixture.phys");
    assert!(success(invoke("compile", &path, &[])).contains("optional backend: GPU"));
    for field in ["hot", "cold", "drift[1]"] {
        let series = |backend: &str| dir.0.join(format!("{field}-{backend}"));
        let output = |backend: &str| {
            invoke(
                "run",
                &path,
                &[
                    "--grid",
                    "27",
                    "--backend",
                    backend,
                    "--field",
                    field,
                    "--pvd",
                    series(backend).to_str().unwrap(),
                    "--pvd-every",
                    "7",
                    "--json",
                ],
            )
        };
        let gpu = output("gpu");
        if gpu.status.code() == Some(3) {
            assert!(String::from_utf8_lossy(&gpu.stderr).contains("no usable GPU adapter"));
            return;
        }
        let report = success(gpu);
        assert!(report.contains(&format!("\"output_field\": \"{field}\"")));
        for component in ["hot", "cold", "drift[0]", "drift[1]"] {
            assert!(report.contains(&format!("\"{component}\": {{")));
        }
        success(output("cpu"));
        let g = Pvd::read(series("gpu").join("series.pvd")).unwrap();
        let c = Pvd::read(series("cpu").join("series.pvd")).unwrap();
        assert_eq!(g.frames().len(), c.frames().len());
        assert!(g.frames().len() > 4);
        for (a, b) in g.frames().iter().zip(c.frames()) {
            assert!((a.time - b.time).abs() < 1e-13);
            let v = read_vti(series("gpu").join(&a.file)).unwrap();
            assert_eq!(v.name, field);
            let reference = read_vti(series("cpu").join(&b.file)).unwrap();
            for (&x, &y) in v.values.iter().zip(&reference.values) {
                assert!((x - y).abs() < 1e-8, "{field}: {x} vs {y}");
            }
        }
    }
}

#[test]
fn region_summary_omits_inactive_cells_and_the_gpu_rejects_newton() {
    let path = example("gpu_shell.phys");
    let cpu = success(invoke("run", &path, &["--grid", "10", "--json"]));
    let read = |name: &str| {
        cpu.split_once(name)
            .unwrap()
            .1
            .split([',', '}'])
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    let n = read("\"active_cells\": ");
    assert!(n > 300. && n < 400.);
    let temp = cpu.split_once("\"temp\": {").unwrap().1;
    let value = |name: &str| {
        temp.split_once(name)
            .unwrap()
            .1
            .split([',', '}'])
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    assert!(value("\"min_si\": ") > 295.);
    assert!((value("\"mean_si\": ") - 300.2).abs() < 1e-12);
    assert!((value("\"integral_si\": ") - 300.2 * n / 1000.).abs() < 1e-12);
    let unsupported = invoke("run", &example("annulus.phys"), &["--backend", "gpu"]);
    assert_eq!(unsupported.status.code(), Some(3));
    assert!(
        String::from_utf8_lossy(&unsupported.stderr).contains("GPU equations require explicit")
    );
}

#[test]
fn region_mesh_runs_on_nonconvex_obj_and_intersects_a_declared_region() {
    let dir = Directory::new();
    let src = example("mesh_heat.phys");
    let mesh = example("../simulation/cross.obj");
    let flags = ["--grid", "16", "--region-mesh", mesh.to_str().unwrap()];
    let plan = success(invoke("compile", &src, &flags));
    assert!(plan.contains("448 active cells"), "{plan}");
    let vti = dir.0.join("cross.vti");
    let mut args = flags.to_vec();
    args.extend(["--json", "--vti", vti.to_str().unwrap()]);
    let report = success(invoke("run", &src, &args));
    assert!(report.contains("\"active_cells\": 448"), "{report}");
    let data = read_vti(vti).unwrap();
    let mut sum = 0.;
    for (i, t) in data.values.iter().enumerate() {
        let indices = [i % 16, i / 16 % 16, i / 256];
        let inside = indices.iter().all(|v| (2..14).contains(v))
            && indices.iter().filter(|&v| (6..10).contains(v)).count() >= 2;
        if inside {
            assert!((289.0..312.).contains(t));
            sum += t;
        } else {
            assert_eq!(*t, 0.);
        }
    }
    assert!((sum / 448. - 300.2).abs() < 1e-11);
    let clipped = dir.0.join("clipped.phys");
    let text = fs::read_to_string(src)
        .unwrap()
        .replace("boundary: no_flux", "region: right")
        .replace(
            "field temp",
            "field right : Scalar<m> @Cell over Block = x[0]\nfield temp",
        );
    fs::write(&clipped, text).unwrap();
    let plan = success(invoke("compile", &clipped, &flags));
    assert!(plan.contains("224 active cells"), "{plan}");
}

#[test]
fn region_mesh_reads_stl_and_rejects_empty_open_and_inapplicable_inputs() {
    let dir = Directory::new();
    let src = example("mesh_heat.phys");
    let stl = dir.0.join("tetra.stl");
    let points = ["0 0 0", "0.8 0 0", "0 0.8 0", "0 0 0.8"];
    let mut text = String::from("solid tetra\n");
    for face in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        text.push_str("facet normal 0 0 0\nouter loop\n");
        for i in face {
            text.push_str(&format!("vertex {}\n", points[i]));
        }
        text.push_str("endloop\nendfacet\n");
    }
    text.push_str("endsolid tetra\n");
    fs::write(&stl, text).unwrap();
    let flags = ["--grid", "8", "--region-mesh", stl.to_str().unwrap()];
    let report = success(invoke("run", &src, &flags));
    assert!(report.contains("active cells: 10"), "{report}");
    let outside = dir.0.join("outside.phys");
    fs::write(
        &outside,
        fs::read_to_string(&src)
            .unwrap()
            .replace("-0.8..0.8", "2..3"),
    )
    .unwrap();
    let open = dir.0.join("open.obj");
    fs::write(&open, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let output = dir.0.join("should-not-exist.vti");
    for (case, mesh) in [
        (&src, &open),
        (&outside, &stl),
        (&example("annulus.phys"), &stl),
        (&example("../simulation/fracture.phys"), &stl),
        (&example("../hot_sphere_3d.phys"), &stl),
    ] {
        let out = invoke(
            "run",
            case,
            &[
                "--region-mesh",
                mesh.to_str().unwrap(),
                "--vti",
                output.to_str().unwrap(),
            ],
        );
        assert_eq!(out.status.code(), Some(2), "{case:?}: {out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("--region-mesh"));
        assert!(out.stdout.is_empty() && !output.exists());
    }
}
