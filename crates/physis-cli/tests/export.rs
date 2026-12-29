//! Acceptance tests for the `--vti`, `--png` and `--pvd` export flags.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use physis_io::{Pvd, read_vti};

const EXE: &str = env!("CARGO_BIN_EXE_physis");
static COUNTER: AtomicU64 = AtomicU64::new(0);

fn example(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("examples")
        .join(name)
}

fn temp_path(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "physis-export-{tag}-{}-{nanos}-{count}",
        std::process::id()
    ))
}

fn run(args: &[&str]) -> Output {
    Command::new(EXE)
        .args(args)
        .output()
        .expect("the physis binary runs")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn two_d_exports_vti_and_png_that_round_trip() {
    let vti = temp_path("two-d.vti");
    let png = temp_path("two-d.png");
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--steps",
        "1",
        "--vti",
        vti.to_str().unwrap(),
        "--png",
        png.to_str().unwrap(),
        "--png-size",
        "32x24",
    ]);
    assert!(output.status.success(), "run failed:\n{}", stderr(&output));
    let report = stderr(&output);
    let vti_bytes = fs::metadata(&vti).unwrap().len();
    let png_bytes = fs::metadata(&png).unwrap().len();
    assert!(
        report.contains(&format!("export: {} ({vti_bytes} bytes)", vti.display())),
        "report does not name the .vti with its size:\n{report}"
    );
    assert!(
        report.contains(&format!("export: {} ({png_bytes} bytes)", png.display())),
        "report does not name the PNG with its size:\n{report}"
    );

    let image = read_vti(&vti).unwrap();
    assert_eq!(image.name, "temperature");
    assert_eq!(image.extent, [128, 128, 1]);
    assert_eq!(image.values.len(), 128 * 128);
    assert!(image.values.iter().all(|value| value.is_finite()));

    let png_data = fs::read(&png).unwrap();
    assert_eq!(&png_data[..8], b"\x89PNG\r\n\x1a\n");
    let width = u32::from_be_bytes(png_data[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(png_data[20..24].try_into().unwrap());
    assert_eq!((width, height), (32, 24));

    let _ = fs::remove_file(&vti);
    let _ = fs::remove_file(&png);
}

#[test]
fn three_d_exports_a_valid_vti_and_rejects_png() {
    let vti = temp_path("three-d.vti");
    let output = run(&[
        "run",
        example("hot_sphere_3d.phys").to_str().unwrap(),
        "--grid",
        "32",
        "--steps",
        "1",
        "--vti",
        vti.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "3D run failed:\n{}",
        stderr(&output)
    );
    let image = read_vti(&vti).unwrap();
    assert_eq!(image.extent, [32, 32, 32]);
    assert_eq!(image.values.len(), 32 * 32 * 32);
    let _ = fs::remove_file(&vti);

    let png = temp_path("three-d.png");
    let rejected = run(&[
        "run",
        example("hot_sphere_3d.phys").to_str().unwrap(),
        "--grid",
        "32",
        "--steps",
        "1",
        "--png",
        png.to_str().unwrap(),
    ]);
    assert_eq!(rejected.status.code(), Some(2));
    assert!(
        stderr(&rejected).contains("--png needs a 2D field"),
        "unexpected rejection:\n{}",
        stderr(&rejected)
    );
    assert!(!png.exists());
}

#[test]
fn pvd_writes_an_end_only_series_by_default_and_can_use_a_cadence() {
    let dir = temp_path("pvd");
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--backend",
        "cpu",
        "--steps",
        "4",
        "--pvd",
        dir.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "PVD run failed:\n{}",
        stderr(&output)
    );
    let collection = dir.join("series.pvd");
    let pvd = Pvd::read(&collection).unwrap();
    assert_eq!(pvd.frames().len(), 1);
    let frame = dir.join(&pvd.frames()[0].file);
    let image = read_vti(&frame).unwrap();
    assert_eq!(image.extent, [128, 128, 1]);

    let cadence = temp_path("pvd-cadence");
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--backend",
        "cpu",
        "--steps",
        "4",
        "--pvd",
        cadence.to_str().unwrap(),
        "--pvd-every",
        "1",
    ]);
    assert!(
        output.status.success(),
        "PVD cadence run failed:\n{}",
        stderr(&output)
    );
    let steps: usize = String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|line| line.strip_prefix("steps: "))
        .and_then(|value| value.trim().parse().ok())
        .expect("the report states the steps taken");
    assert!(steps > 1, "the cadence test needs more than one step");
    let pvd = Pvd::read(cadence.join("series.pvd")).unwrap();
    assert_eq!(pvd.frames().len(), steps);
    for frame in pvd.frames() {
        let image = read_vti(cadence.join(&frame.file)).unwrap();
        assert_eq!(image.extent, [128, 128, 1]);
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&cadence);
}

#[test]
fn png_size_without_png_is_rejected() {
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--steps",
        "1",
        "--png-size",
        "32x32",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--png-size requires --png"));
}

#[test]
fn conflicting_exports_preserve_the_module_and_existing_collection() {
    let dir = temp_path("conflict");
    fs::create_dir(&dir).unwrap();
    let input = dir.join("source.phys");
    let source = fs::read(example("conduction_2d.phys")).unwrap();
    fs::write(&input, &source).unwrap();
    let index = dir.join("series.pvd");
    fs::write(&index, b"previous collection").unwrap();
    let out = dir.join("result.vti");
    let frame = dir.join("frame-0000.vti");
    let alias = dir.join("missing/../source.phys");
    #[cfg(unix)]
    let hard_link = dir.join("link.phys");
    #[cfg(unix)]
    fs::hard_link(&input, &hard_link).unwrap();
    for (vti, flag, other) in [
        (&input, "--png", &out),
        (&alias, "--png", &out),
        #[cfg(unix)]
        (&hard_link, "--png", &out),
        (&out, "--png", &out),
        (&index, "--pvd", &dir),
        (&frame, "--pvd", &dir),
    ] {
        let result = run(&[
            "run",
            input.to_str().unwrap(),
            "--backend",
            "cpu",
            "--steps",
            "1",
            "--vti",
            vti.to_str().unwrap(),
            flag,
            other.to_str().unwrap(),
        ]);
        assert_eq!(result.status.code(), Some(2));
        assert!(stderr(&result).contains("conflicts"), "{}", stderr(&result));
    }
    assert_eq!(fs::read(&input).unwrap(), source);
    assert_eq!(fs::read(&index).unwrap(), b"previous collection");
    assert!(!frame.exists());
    assert!(!out.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rectangular_grid_report_matches_export_spacing() {
    let path = temp_path("rectangular.phys");
    let vti = temp_path("rectangular.vti");
    let source = fs::read_to_string(example("tissue_oxygen_2d.phys")).unwrap();
    fs::write(
        &path,
        source.replace(", 0..1), adaptive", ", 0..0.5), adaptive"),
    )
    .unwrap();
    let output = run(&[
        "run",
        path.to_str().unwrap(),
        "--backend",
        "cpu",
        "--grid",
        "8",
        "--steps",
        "1",
        "--json",
        "--vti",
        vti.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let json = String::from_utf8(output.stdout).unwrap();
    let [dx, dy, _] = read_vti(&vti).unwrap().spacing;
    assert_eq!([dx, dy], [0.000125, 0.0000625]);
    assert!(
        json.contains(&format!("\"dx\": {dx:?}, \"dy\": {dy:?}")),
        "{json}"
    );
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(vti);
}
