//! End-to-end export of a synthetic hot spot into a temporary directory.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use physis_discir::{Grid2D, Grid3D, Location, Location3D, Scalar2D, Scalar3D, Vector3D};
use physis_io::{
    HeatmapOptions, Pvd, SeriesWriter, VtiFrame, VtiImage, read_vti, render_heatmap, write_png,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("physis-io-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn hotspot() -> Scalar2D {
    let grid = Grid2D::square(1.0, 64).unwrap();
    Scalar2D::from_fn(grid, Location::Cell, |x, y| {
        let dx = x - 0.5;
        let dy = y - 0.5;
        (-((dx * dx + dy * dy) / (2.0 * 0.08 * 0.08))).exp()
    })
}

#[test]
fn writes_hotspot_vti_and_png_into_a_temp_directory() {
    let field = hotspot();
    let dir = temp_dir("hotspot");

    let vti_path = dir.join("hotspot.vti");
    let native_path = dir.join("hotspot-64.png");
    let png_path = dir.join("hotspot-512.png");

    let image = VtiImage::from_scalar(&field, "temperature");
    image.write(&vti_path).unwrap();
    let back = read_vti(&vti_path).unwrap();
    assert_eq!(back, image);
    assert_eq!(back.extent, [64, 64, 1]);

    let native = render_heatmap(&field, &HeatmapOptions::new(64, 64)).unwrap();
    write_png(&native, &native_path).unwrap();
    let heatmap = render_heatmap(&field, &HeatmapOptions::new(512, 512)).unwrap();
    write_png(&heatmap, &png_path).unwrap();

    for (path, expected) in [(&native_path, 64u32), (&png_path, 512)] {
        let png = fs::read(path).unwrap();
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        assert_eq!(
            u32::from_be_bytes(png[16..20].try_into().unwrap()),
            expected
        );
        assert_eq!(
            u32::from_be_bytes(png[20..24].try_into().unwrap()),
            expected
        );
    }

    let vti_size = fs::metadata(&vti_path).unwrap().len();
    let native_size = fs::metadata(&native_path).unwrap().len();
    let png_size = fs::metadata(&png_path).unwrap().len();
    assert_eq!(vti_size as usize, image.to_bytes().len());
    assert!(native_size < png_size);
    println!("hotspot.vti: {vti_size} bytes");
    println!("hotspot-64.png: {native_size} bytes (64x64)");
    println!("hotspot-512.png: {png_size} bytes (512x512)");

    fs::remove_dir_all(&dir).unwrap();
}

fn hotspot3d() -> Scalar3D {
    let grid = Grid3D::cube(1.0, 64).unwrap();
    Scalar3D::from_fn(grid, Location3D::Cell, |x, y, z| {
        let dx = x - 0.5;
        let dy = y - 0.5;
        let dz = z - 0.5;
        (-((dx * dx + dy * dy + dz * dz) / (2.0 * 0.08 * 0.08))).exp()
    })
}

#[test]
fn measures_a_64_cubed_frame_and_a_ten_frame_series() {
    let field = hotspot3d();
    let image = VtiImage::from_scalar3d(&field, "temperature");
    assert_eq!(image.extent, [64, 64, 64]);
    assert_eq!(image.origin, [0.5 / 64.0, 0.5 / 64.0, 0.5 / 64.0]);
    assert_eq!(image.spacing, [1.0 / 64.0, 1.0 / 64.0, 1.0 / 64.0]);

    let dir = temp_dir("series-64");
    let bytes = image.to_bytes();
    let frame_size = bytes.len();

    let mut series = SeriesWriter::create(&dir, "series.pvd").unwrap();
    for step in 0..10 {
        let path = dir.join(format!("frame-{step:04}.vti"));
        fs::write(&path, &bytes).unwrap();
        series.add_frame(step as f64 * 0.01, &path).unwrap();
    }
    let pvd_size = fs::metadata(series.collection_path()).unwrap().len();

    let back = Pvd::read(series.collection_path()).unwrap();
    assert_eq!(back.frames().len(), 10);
    let times: Vec<f64> = back.frames().iter().map(|frame| frame.time).collect();
    assert_eq!(
        times,
        (0..10).map(|step| step as f64 * 0.01).collect::<Vec<_>>()
    );
    assert_eq!(back.frames()[9].file, "frame-0009.vti");

    let payload = 64 * 64 * 64 * 8;
    assert_eq!(image.payload_len(), payload);
    assert!(frame_size > payload);
    println!("frame-64^3.vti: {frame_size} bytes ({payload} payload)");
    println!("series-of-10.pvd: {pvd_size} bytes");
    println!(
        "10-frame series: {} bytes total",
        frame_size * 10 + pvd_size as usize
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn measures_a_64_cubed_velocity_frame() {
    let grid = Grid3D::cube(1.0, 64).unwrap();
    let mut velocity = Vector3D::vector_cell(grid);
    for (i, j, k) in
        (0..64).flat_map(|k| (0..64).flat_map(move |j| (0..64).map(move |i| (i, j, k))))
    {
        velocity.set(
            i,
            j,
            k,
            [
                (i as f64) / 64.0,
                (j as f64) / 64.0 - 0.5,
                0.25 * ((k as f64) / 64.0),
            ],
        );
    }
    let frame = VtiFrame::from_vector3d(&velocity, "velocity");
    let bytes = frame.to_bytes();
    let velocity_payload = 64 * 64 * 64 * 3 * 8;
    let magnitude_payload = 64 * 64 * 64 * 8;
    assert_eq!(frame.payload_len(), velocity_payload + magnitude_payload);
    println!(
        "velocity-64^3.vti: {} bytes ({velocity_payload} velocity + {magnitude_payload} magnitude)",
        bytes.len()
    );

    let back = VtiFrame::from_bytes(&bytes).unwrap();
    assert_eq!(back.fields[0].components, 3);
    assert_eq!(back.fields[1].name, "velocity_magnitude");
    assert_eq!(back.fields[0].values[3], 1.0 / 64.0);
    assert_eq!(back.fields[0].values[4], -0.5);
}
