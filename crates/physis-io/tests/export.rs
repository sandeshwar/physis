//! End-to-end export of a synthetic hot spot into a temporary directory.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use physis_discir::{Grid2D, Location, Scalar2D};
use physis_io::{HeatmapOptions, VtiImage, read_vti, render_heatmap, write_png};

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
