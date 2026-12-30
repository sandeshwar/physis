//! Acceptance tests for the `--vti`, `--png` and `--pvd` export flags.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use physis_io::{INFERNO, Pvd, read_vti};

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

/// Decodes the RGBA PNGs written by `physis-io` (8-bit, stored deflate blocks).
fn decode_rgba_png(data: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&data[..8], b"\x89PNG\r\n\x1a\n", "PNG signature");
    let mut at = 8;
    let (mut width, mut height) = (0u32, 0u32);
    let mut idat = Vec::new();
    while at + 12 <= data.len() {
        let len = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let kind = &data[at + 4..at + 8];
        let body = &data[at + 8..at + 8 + len];
        at += 12 + len;
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(body[0..4].try_into().unwrap());
                height = u32::from_be_bytes(body[4..8].try_into().unwrap());
                assert_eq!(body[8], 8, "8-bit PNG expected");
                assert_eq!(body[9], 6, "RGBA PNG expected");
            }
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
    }
    assert_eq!(&idat[..2], &[0x78, 0x01], "stored zlib stream expected");
    let mut pos = 2;
    let mut raw = Vec::new();
    loop {
        let flags = idat[pos];
        pos += 1;
        assert_eq!(flags & 0x06, 0, "stored deflate block expected");
        let len = u16::from_le_bytes(idat[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 4;
        raw.extend_from_slice(&idat[pos..pos + len]);
        pos += len;
        if flags & 1 != 0 {
            break;
        }
    }
    let stride = width as usize * 4;
    let mut pixels = Vec::with_capacity(stride * height as usize);
    for y in 0..height as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        assert_eq!(row[0], 0, "filter type 0 expected");
        pixels.extend_from_slice(&row[1..]);
    }
    (width, height, pixels)
}

fn rgba(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    pixels[at..at + 4].try_into().unwrap()
}

fn is_lut(rgb: [u8; 3]) -> bool {
    INFERNO.contains(&rgb)
}

/// A rectangular 2:1 domain (100 cm x 50 cm) so the physical aspect ratio is
/// distinguishable from the square 32 x 32 cell grid.
const RECT_PROGRAM: &str = "domain Sheet : Volume2D<cm> [box: (0..100, 0..50), boundary: periodic]\n\
material Mixture { diffusivity: 0.002<m²/s>, rate: 1.0<1/s> }\n\
field a : Scalar<mol/m³> @Cell over Sheet = (1 + 0.5 * cos(6.283185307179586 * x[0] / 8<cm>)) * 1<mol/m³>\n\
law Conduct(m: Mixture) over Sheet { ∂a/∂t == m.diffusivity * ∇ · (∇a) }\n\
solve Steady for 0.01<s> { max_dt : 1<ms> }\n";

/// Column runs that contain inferno-ramp pixels: the plot and the colourbar.
fn lut_column_runs(pixels: &[u8], width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for x in 0..width {
        let has = (0..height).any(|y| {
            let p = rgba(pixels, width, x, y);
            p[3] == 255 && is_lut([p[0], p[1], p[2]])
        });
        if !has {
            continue;
        }
        match runs.last_mut() {
            Some((_, end)) if *end + 1 == x => *end = x,
            _ => runs.push((x, x)),
        }
    }
    runs
}

fn opaque_bounds(pixels: &[u8], width: u32, height: u32) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for y in 0..height {
        for x in 0..width {
            if rgba(pixels, width, x, y)[3] != 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    (x0, y0, x1, y1)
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
fn png_keeps_physical_aspect_and_draws_colourbar_axes_and_title() {
    let dir = temp_path("rect");
    fs::create_dir_all(&dir).unwrap();
    let program = dir.join("rect.phys");
    fs::write(&program, RECT_PROGRAM).unwrap();
    let png = dir.join("rect.png");
    let output = run(&[
        "run",
        program.to_str().unwrap(),
        "--backend",
        "cpu",
        "--grid",
        "32",
        "--steps",
        "1",
        "--field",
        "a",
        "--png",
        png.to_str().unwrap(),
        "--png-size",
        "320x220",
    ]);
    assert!(output.status.success(), "run failed:\n{}", stderr(&output));
    let data = fs::read(&png).unwrap();
    let (width, height, pixels) = decode_rgba_png(&data);
    assert_eq!((width, height), (320, 220));

    // The annotated figure has two LUT-coloured regions: the wide plot and a
    // narrow 12-pixel colourbar (10 gradient columns inside its 1-pixel frame).
    let runs = lut_column_runs(&pixels, width, height);
    let wide: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a > 20).collect();
    let narrow: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a <= 20).collect();
    assert_eq!(wide.len(), 1, "expected one plot region, got {runs:?}");
    assert!(
        narrow.iter().any(|(a, b)| b - a + 3 == 12),
        "expected a 12-pixel colourbar, got {runs:?}"
    );
    let (x0, x1) = wide[0];
    let (mut y0, mut y1) = (u32::MAX, 0u32);
    for y in 0..height {
        for x in x0..=x1 {
            let p = rgba(&pixels, width, x, y);
            if p[3] == 255 && is_lut([p[0], p[1], p[2]]) {
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    let aspect = (x1 - x0 + 1) as f64 / (y1 - y0 + 1) as f64;
    assert!(
        (aspect - 2.0).abs() < 0.1,
        "2:1 physical domain must stay 2:1 in the plot, got {aspect}"
    );

    // Opaque non-LUT pixels are the frame, tick marks, title and numeric
    // labels: the legend is really drawn, not just a bare ramp.
    let legend = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let p = rgba(&pixels, width, x, y);
            p[3] == 255 && !is_lut([p[0], p[1], p[2]])
        })
        .count();
    assert!(legend > 50, "legend pixels: {legend}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn small_png_letterboxes_instead_of_stretching() {
    // With a canvas below the legend size the export falls back to a plain
    // aspect-fitted heatmap: a square field in 96x64 stays 64x64 with
    // transparent padding left and right.
    let png = temp_path("letterbox.png");
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--backend",
        "cpu",
        "--steps",
        "1",
        "--png",
        png.to_str().unwrap(),
        "--png-size",
        "96x64",
    ]);
    assert!(output.status.success(), "run failed:\n{}", stderr(&output));
    let data = fs::read(&png).unwrap();
    let (width, height, pixels) = decode_rgba_png(&data);
    assert_eq!((width, height), (96, 64));
    let (x0, y0, x1, y1) = opaque_bounds(&pixels, width, height);
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    assert_eq!(bw, bh, "square field must not be stretched: {bw}x{bh}");
    assert!(
        (60..=64).contains(&bw),
        "expected a 64-pixel plot, got {bw}"
    );
    assert_eq!(x0, (width - bw) / 2, "field should be centred horizontally");
    assert_eq!(y0, 0, "field fills the height");
    // The padding columns are transparent, not black/opaque.
    assert_eq!(rgba(&pixels, width, 0, height / 2)[3], 0);
    assert_eq!(rgba(&pixels, width, width - 1, height / 2)[3], 0);
    let _ = fs::remove_file(&png);
}

#[test]
fn default_png_size_is_a_legend_sized_figure() {
    let png = temp_path("figure.png");
    let output = run(&[
        "run",
        example("conduction_2d.phys").to_str().unwrap(),
        "--backend",
        "cpu",
        "--steps",
        "1",
        "--png",
        png.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "run failed:\n{}", stderr(&output));
    let data = fs::read(&png).unwrap();
    let (width, height, pixels) = decode_rgba_png(&data);
    assert!(
        width > 450 && height > 450,
        "default PNG should be a 512-pixel plot plus legend margins, got {width}x{height}"
    );
    let runs = lut_column_runs(&pixels, width, height);
    let wide: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a > 20).collect();
    let narrow: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a <= 20).collect();
    assert_eq!(wide.len(), 1, "expected one plot region, got {runs:?}");
    assert!(
        narrow.iter().any(|(a, b)| b - a + 3 == 12),
        "expected a colourbar in the default figure, got {runs:?}"
    );
    let _ = fs::remove_file(&png);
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
