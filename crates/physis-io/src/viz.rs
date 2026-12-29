//! Visualisation helpers built on plain fields: volume ray marching,
//! streamlines, axis sections and uncertainty overlays.
//!
//! Everything here is pure computation on slices. Indexing convention for
//! 3D fields throughout: `field[(k * ny + j) * nx + i]` with `dims = [nx, ny, nz]`
//! (x fastest, then y, then z). 2D fields use `field[j * nx + i]`.
//!
//! Ray marching convention: the world is the unit box `[0, 1]^3`. The camera
//! sits in the direction `(cos el cos az, cos el sin az, sin el)` from the box
//! centre, where `azimuth` and `elevation` are in radians. Rays are
//! orthographic, parallel to the view direction. Image column `0..dims[0]`
//! runs along the right vector `u` and image row `0..dims[1]` along the up
//! vector `v`, both orthonormalised from the view direction (world z is the
//! preferred up, replaced by world x near the poles). Output is grayscale
//! emission-absorption: white emission, absorption coefficient equal to the
//! trilinearly sampled density.
//!
//! Streamline convention: the velocity grid spans the unit square
//! `[0, 1]^2` with samples at `i / (nx - 1)`, `j / (ny - 1)` (a single
//! sample along an axis is constant along it). Seeds and returned points
//! are in world coordinates on that square.

use std::error::Error;
use std::fmt;

use physis_discir::{Grid2D, Location, Scalar2D};

use crate::heatmap::{HeatmapOptions, render_heatmap};
use crate::png::RgbaImage;

/// Errors returned by the fallible visualisation helpers.
#[derive(Clone, Debug, PartialEq)]
pub enum VizError {
    /// Field length does not match the declared dimensions, or a dimension
    /// is zero.
    DimensionMismatch(String),
    /// Section index out of range: `(index, extent)` where `extent` is the
    /// size of the chosen axis.
    OutOfRange(usize, usize),
}

impl fmt::Display for VizError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VizError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            VizError::OutOfRange(index, extent) => {
                write!(f, "index {index} out of range for extent {extent}")
            }
        }
    }
}

impl Error for VizError {}

/// A coordinate axis for [`section`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// The `x` axis; a section is a `y` by `z` plane.
    X,
    /// The `y` axis; a section is an `x` by `z` plane.
    Y,
    /// The `z` axis; a section is an `x` by `y` plane.
    Z,
}

fn checked_volume(dims: [usize; 3]) -> Result<usize, VizError> {
    if dims.contains(&0) {
        return Err(VizError::DimensionMismatch(format!(
            "dimensions must be positive, got {dims:?}"
        )));
    }
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            VizError::DimensionMismatch(format!("dimensions {dims:?} overflow usize"))
        })
    })
}

fn validate_field(field: &[f64], dims: [usize; 3]) -> Result<usize, VizError> {
    let expected = checked_volume(dims)?;
    if field.len() != expected {
        return Err(VizError::DimensionMismatch(format!(
            "field length {} does not match dims {dims:?} (expected {expected})",
            field.len()
        )));
    }
    Ok(expected)
}

/// Extracts the plane perpendicular to `axis` at index `k`.
///
/// Ordering of the returned slice: for [`Axis::Z`] it is `nx * ny` with x
/// fastest; for [`Axis::Y`] it is `nx * nz` with x fastest and z slowest;
/// for [`Axis::X`] it is `ny * nz` with y fastest and z slowest.
///
/// # Errors
///
/// [`VizError::DimensionMismatch`] if `field` does not have `dims` entries
/// (or a dimension is zero), [`VizError::OutOfRange`] if `k` is not below
/// the extent of `axis`.
pub fn section(
    field: &[f64],
    dims: [usize; 3],
    axis: Axis,
    k: usize,
) -> Result<Vec<f64>, VizError> {
    validate_field(field, dims)?;
    let [nx, ny, nz] = dims;
    let extent = match axis {
        Axis::X => nx,
        Axis::Y => ny,
        Axis::Z => nz,
    };
    if k >= extent {
        return Err(VizError::OutOfRange(k, extent));
    }
    Ok(match axis {
        Axis::Z => {
            let start = k * nx * ny;
            field[start..start + nx * ny].to_vec()
        }
        Axis::Y => (0..nz)
            .flat_map(|z| (0..nx).map(move |i| field[(z * ny + k) * nx + i]))
            .collect(),
        Axis::X => (0..nz)
            .flat_map(|z| (0..ny).map(move |j| field[(z * ny + j) * nx + k]))
            .collect(),
    })
}

/// Plane at `z = k`, of size `nx * ny`. See [`section`].
pub fn section_z(field: &[f64], dims: [usize; 3], k: usize) -> Result<Vec<f64>, VizError> {
    section(field, dims, Axis::Z, k)
}

/// Plane at `y = k`, of size `nx * nz`. See [`section`].
pub fn section_y(field: &[f64], dims: [usize; 3], k: usize) -> Result<Vec<f64>, VizError> {
    section(field, dims, Axis::Y, k)
}

/// Plane at `x = k`, of size `ny * nz`. See [`section`].
pub fn section_x(field: &[f64], dims: [usize; 3], k: usize) -> Result<Vec<f64>, VizError> {
    section(field, dims, Axis::X, k)
}

fn axis_pair(v: f64, n: usize) -> (usize, usize, f64) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let g = v.clamp(0.0, 1.0) * (n - 1) as f64;
    let i0 = (g.floor() as usize).min(n - 2);
    (i0, i0 + 1, (g - i0 as f64).clamp(0.0, 1.0))
}

fn trilinear(density: &[f64], dims: [usize; 3], p: [f64; 3]) -> f64 {
    let [nx, ny, nz] = dims;
    let (i0, i1, fx) = axis_pair(p[0], nx);
    let (j0, j1, fy) = axis_pair(p[1], ny);
    let (k0, k1, fz) = axis_pair(p[2], nz);
    let at = |i: usize, j: usize, k: usize| density[(k * ny + j) * nx + i];
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let c00 = lerp(at(i0, j0, k0), at(i1, j0, k0), fx);
    let c10 = lerp(at(i0, j1, k0), at(i1, j1, k0), fx);
    let c01 = lerp(at(i0, j0, k1), at(i1, j0, k1), fx);
    let c11 = lerp(at(i0, j1, k1), at(i1, j1, k1), fx);
    lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Orthographic emission-absorption ray marching over the unit box.
///
/// Returns grayscale intensities in `[0, 1]`, row-major, of size
/// `dims[0] * dims[1]`: one value per image column and row. Each ray is
/// marched with `steps` samples spread evenly over its chord through the
/// box (sample spacing `dt = chord_length / steps`); at each sample the
/// absorption coefficient is the trilinearly sampled density (negative or
/// non-finite samples count as zero) and the emission is white, so a
/// uniform density `sigma` yields exactly `1 - exp(-sigma * L)` per ray
/// with `L` that ray chord length through the box. Rays missing the box
/// `steps == 0`, or a zero image dimension, yield zeros.
///
/// # Panics
///
/// Panics if `density.len()` is not `dims[0] * dims[1] * dims[2]` (with all
/// dimensions positive).
pub fn raymarch_volume(
    density: &[f64],
    dims: [usize; 3],
    azimuth: f64,
    elevation: f64,
    steps: usize,
) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (width, height) = (dims[0], dims[1]);
    if width == 0 || height == 0 {
        return Vec::new();
    }
    assert!(
        nx > 0 && ny > 0 && nz > 0 && density.len() == nx * ny * nz,
        "density length {} does not match dims {dims:?}",
        density.len()
    );
    let mut out = vec![0.0; width * height];
    if steps == 0 {
        return out;
    }
    let to_camera = [
        elevation.cos() * azimuth.cos(),
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
    ];
    let forward = [-to_camera[0], -to_camera[1], -to_camera[2]];
    let preferred_up = if forward[2].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let right = normalize(cross(forward, preferred_up));
    let up = cross(right, forward);
    let centre = [0.5, 0.5, 0.5];
    let base = [
        centre[0] + to_camera[0] * 2.0,
        centre[1] + to_camera[1] * 2.0,
        centre[2] + to_camera[2] * 2.0,
    ];
    for iy in 0..height {
        let t = ((iy as f64 + 0.5) / height as f64) * 2.0 - 1.0;
        for ix in 0..width {
            let s = ((ix as f64 + 0.5) / width as f64) * 2.0 - 1.0;
            let origin = [
                base[0] + right[0] * s + up[0] * t,
                base[1] + right[1] * s + up[1] * t,
                base[2] + right[2] * s + up[2] * t,
            ];
            let Some((t_enter, t_exit)) = box_chord(origin, forward) else {
                continue;
            };
            let chord = t_exit - t_enter;
            if chord <= 0.0 || chord.is_nan() {
                continue;
            }
            let dt = chord / steps as f64;
            let mut transmittance = 1.0f64;
            let mut intensity = 0.0f64;
            for step in 0..steps {
                let dist = t_enter + (step as f64 + 0.5) * dt;
                let p = [
                    origin[0] + forward[0] * dist,
                    origin[1] + forward[1] * dist,
                    origin[2] + forward[2] * dist,
                ];
                let sigma = trilinear(density, dims, p);
                let sigma = if sigma.is_finite() && sigma > 0.0 {
                    sigma
                } else {
                    0.0
                };
                let absorbed = (-sigma * dt).exp();
                intensity += transmittance * (1.0 - absorbed);
                transmittance *= absorbed;
                if transmittance <= 0.0 {
                    break;
                }
            }
            out[iy * width + ix] = intensity.clamp(0.0, 1.0);
        }
    }
    out
}

fn box_chord(origin: [f64; 3], dir: [f64; 3]) -> Option<(f64, f64)> {
    let mut t_enter = f64::NEG_INFINITY;
    let mut t_exit = f64::INFINITY;
    for axis in 0..3 {
        if dir[axis].abs() < 1e-15 {
            if origin[axis] < 0.0 || origin[axis] > 1.0 {
                return None;
            }
            continue;
        }
        let t1 = (0.0 - origin[axis]) / dir[axis];
        let t2 = (1.0 - origin[axis]) / dir[axis];
        t_enter = t_enter.max(t1.min(t2));
        t_exit = t_exit.min(t1.max(t2));
    }
    if t_exit > t_enter && t_exit > 0.0 {
        Some((t_enter.max(0.0), t_exit))
    } else {
        None
    }
}

fn bilinear(field: &[f64], nx: usize, ny: usize, x: f64, y: f64) -> f64 {
    let (i0, i1, fx) = axis_pair(x, nx);
    let (j0, j1, fy) = axis_pair(y, ny);
    let at = |i: usize, j: usize| field[j * nx + i];
    let lo = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * fx;
    let hi = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * fx;
    lo + (hi - lo) * fy
}

/// Advects streamlines with classical RK4 and bilinear velocity samples.
///
/// `vx` and `vy` are row-major grids of length `nx * ny` over the unit
/// square (see the module docs). Each returned streamline starts at its
/// seed and gains one point per step, up to `max_steps` steps; it stops
/// before the first point that would leave `[0, 1]^2`. A seed outside the
/// square yields an empty streamline. A non-positive or non-finite `dt`
/// yields seed-only streamlines for seeds inside the square.
///
/// # Panics
///
/// Panics if `vx.len() != nx * ny` or `vy.len() != nx * ny`, or if `nx` or
/// `ny` is zero.
pub fn streamlines(
    vx: &[f64],
    vy: &[f64],
    nx: usize,
    ny: usize,
    seeds: &[[f64; 2]],
    dt: f64,
    max_steps: usize,
) -> Vec<Vec<[f64; 2]>> {
    assert!(
        nx > 0 && ny > 0 && vx.len() == nx * ny && vy.len() == nx * ny,
        "velocity lengths {} and {} do not match grid {nx} x {ny}",
        vx.len(),
        vy.len()
    );
    let velocity = |p: [f64; 2]| -> [f64; 2] {
        [
            bilinear(vx, nx, ny, p[0], p[1]),
            bilinear(vy, nx, ny, p[0], p[1]),
        ]
    };
    let inside = |p: [f64; 2]| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]);
    seeds
        .iter()
        .map(|&seed| {
            if !inside(seed) {
                return Vec::new();
            }
            let mut line = vec![seed];
            if dt <= 0.0 || !dt.is_finite() {
                return line;
            }
            let mut p = seed;
            for _ in 0..max_steps {
                let k1 = velocity(p);
                let k2 = velocity([p[0] + 0.5 * dt * k1[0], p[1] + 0.5 * dt * k1[1]]);
                let k3 = velocity([p[0] + 0.5 * dt * k2[0], p[1] + 0.5 * dt * k2[1]]);
                let k4 = velocity([p[0] + dt * k3[0], p[1] + dt * k3[1]]);
                let next = [
                    p[0] + dt * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
                    p[1] + dt * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
                ];
                if !inside(next) {
                    break;
                }
                line.push(next);
                p = next;
            }
            line
        })
        .collect()
}

/// Normalises `std` to alpha values in `[0, 1]` by its maximum finite
/// entry. A non-positive maximum (including an all-zero field) yields
/// zeros; negative and non-finite entries map to zero. Never NaN.
pub fn uncertainty_alpha(std: &[f64]) -> Vec<f64> {
    let max = std
        .iter()
        .fold(0.0f64, |m, &v| if v.is_finite() { m.max(v) } else { m });
    if max <= 0.0 || max.is_nan() {
        return vec![0.0; std.len()];
    }
    std.iter()
        .map(|&v| {
            if v.is_finite() {
                (v / max).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// Renders `mean` with the crate heatmap ramp and writes the normalised
/// `std` (see [`uncertainty_alpha`]) into the alpha channel, so uncertain
/// cells are the most opaque. Resampling to `options` pixels matches
/// [`render_heatmap`] exactly (nearest neighbour, rows flipped).
///
/// # Errors
///
/// [`VizError::DimensionMismatch`] if `nx` or `ny` is zero, if `mean` or
/// `std` does not have `nx * ny` entries, or if the requested image cannot
/// be built.
pub fn render_uncertainty_rgba(
    mean: &[f64],
    std: &[f64],
    nx: usize,
    ny: usize,
    options: &HeatmapOptions,
) -> Result<RgbaImage, VizError> {
    if mean.len() != std.len() || nx == 0 || ny == 0 || mean.len() != nx * ny {
        return Err(VizError::DimensionMismatch(format!(
            "mean length {}, std length {}, grid {nx} x {ny}",
            mean.len(),
            std.len()
        )));
    }
    let grid = Grid2D::new(0.0, 0.0, 1.0, 1.0, nx, ny)
        .map_err(|e| VizError::DimensionMismatch(format!("cannot build {nx} x {ny} grid: {e}")))?;
    let mut field = Scalar2D::new(grid, Location::Cell);
    for j in 0..ny {
        for i in 0..nx {
            field.set(i, j, [mean[j * nx + i]]);
        }
    }
    let mut image = render_heatmap(&field, options).map_err(|e| {
        VizError::DimensionMismatch(format!("cannot render {nx} x {ny} field: {e}"))
    })?;
    let alpha = uncertainty_alpha(std);
    let sample = |pixel: u32, pixels: u32, samples: usize| {
        ((2 * u64::from(pixel) + 1) * samples as u64 / (2 * u64::from(pixels))) as usize
    };
    for py in 0..options.height {
        let j = sample(options.height - 1 - py, options.height, ny);
        for px in 0..options.width {
            let i = sample(px, options.width, nx);
            let a = (alpha[j * nx + i] * 255.0).round().clamp(0.0, 255.0) as u8;
            let mut color = image.pixel(px, py);
            color[3] = a;
            image.set(px, py, color);
        }
    }
    Ok(image)
}

/// [`render_uncertainty_rgba`] at the native `nx` by `ny` pixel size.
///
/// # Errors
///
/// Same as [`render_uncertainty_rgba`].
pub fn uncertainty_band_png(
    mean: &[f64],
    std: &[f64],
    nx: usize,
    ny: usize,
) -> Result<RgbaImage, VizError> {
    let width = u32::try_from(nx)
        .map_err(|_| VizError::DimensionMismatch(format!("width {nx} does not fit u32")))?;
    let height = u32::try_from(ny)
        .map_err(|_| VizError::DimensionMismatch(format!("height {ny} does not fit u32")))?;
    render_uncertainty_rgba(mean, std, nx, ny, &HeatmapOptions::new(width, height))
}

/// Converts grayscale values in `[0, 1]` (clamped; non-finite maps to 0)
/// to an opaque RGBA image of `width` by `height`.
///
/// # Errors
///
/// [`VizError::DimensionMismatch`] if `gray.len() != width * height` or
/// the image cannot be built.
pub fn to_grayscale_rgba(gray: &[f64], width: usize, height: usize) -> Result<RgbaImage, VizError> {
    if gray.len() != width * height {
        return Err(VizError::DimensionMismatch(format!(
            "gray length {} does not match {width} x {height}",
            gray.len()
        )));
    }
    let mut pixels = Vec::with_capacity(gray.len() * 4);
    for &v in gray {
        let byte = if v.is_finite() {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            0
        };
        pixels.extend_from_slice(&[byte, byte, byte, 255]);
    }
    RgbaImage::from_rgba(width as u32, height as u32, pixels)
        .map_err(|e| VizError::DimensionMismatch(format!("cannot build image: {e}")))
}

#[cfg(test)]
mod tests {
    use super::{
        Axis, VizError, raymarch_volume, render_uncertainty_rgba, section, section_x, section_y,
        section_z, streamlines, to_grayscale_rgba, uncertainty_alpha, uncertainty_band_png,
    };
    use crate::heatmap::HeatmapOptions;
    use crate::png::encode_png;

    #[test]
    fn raymarch_zero_density_all_zero_and_dims() {
        let dims = [4, 4, 4];
        let density = vec![0.0; 64];
        let img = raymarch_volume(&density, dims, 0.3, 0.2, 16);
        assert_eq!(img.len(), 16);
        assert!(img.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn raymarch_uniform_centre_matches_analytic() {
        // Image dims override the 5x5x5 volume: 9x9 image, centre pixel on
        // the central ray, whose chord through the unit box is 1 / max|d|.
        let (az, el, sigma) = (0.6f64, 0.4f64, 2.0f64);
        let density = vec![sigma; 125];
        let img = raymarch_volume(&density, [5, 5, 5], az, el, 64);
        assert_eq!(img.len(), 25);
        let d = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
        let chord = 1.0 / d.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let analytic = 1.0 - (-sigma * chord).exp();
        let centre = img[12];
        eprintln!(
            "raymarch centre pixel: measured {centre:.6}, analytic {analytic:.6} (sigma {sigma}, chord {chord:.6})"
        );
        assert!(
            (centre - analytic).abs() <= 0.15 * analytic,
            "centre {centre} vs analytic {analytic}"
        );
        // Axis-aligned view: chord exactly 1, analytic 1 - exp(-2).
        let img = raymarch_volume(&density, [5, 5, 5], 0.0, 0.0, 64);
        let analytic = 1.0 - (-2.0f64).exp();
        eprintln!(
            "raymarch axis-aligned centre pixel: measured {:.6}, analytic {analytic:.6}",
            img[12]
        );
        assert!((img[12] - analytic).abs() <= 0.15 * analytic);
    }

    #[test]
    fn raymarch_output_in_unit_range() {
        let mut density = vec![0.0; 8 * 8 * 8];
        for (idx, v) in density.iter_mut().enumerate() {
            *v = (idx % 7) as f64;
        }
        let img = raymarch_volume(&density, [8, 8, 8], 1.1, -0.3, 32);
        assert_eq!(img.len(), 64);
        assert!(img.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(img.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn streamlines_uniform_flow_exact() {
        let (nx, ny) = (8, 8);
        let vx = vec![1.0; nx * ny];
        let vy = vec![0.5; nx * ny];
        let lines = streamlines(&vx, &vy, nx, ny, &[[0.1, 0.1]], 0.01, 10);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].len(), 11);
        let last = lines[0][10];
        eprintln!("uniform streamline end: {last:?}, expected [0.2, 0.15]");
        assert!((last[0] - 0.2).abs() < 1e-12, "x = {}", last[0]);
        assert!((last[1] - 0.15).abs() < 1e-12, "y = {}", last[1]);
    }

    #[test]
    fn streamlines_rotation_stays_on_circle() {
        let (nx, ny) = (33, 33);
        let mut vx = vec![0.0; nx * ny];
        let mut vy = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let x = i as f64 / (nx - 1) as f64;
                let y = j as f64 / (ny - 1) as f64;
                vx[j * nx + i] = -(y - 0.5);
                vy[j * nx + i] = x - 0.5;
            }
        }
        let lines = streamlines(&vx, &vy, nx, ny, &[[0.75, 0.5]], 0.01, 100);
        let line = &lines[0];
        assert_eq!(line.len(), 101);
        let mut max_drift = 0.0f64;
        for p in line {
            let r = ((p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2)).sqrt();
            max_drift = max_drift.max((r - 0.25).abs());
        }
        eprintln!("rotation streamline max radius drift: {max_drift:.3e}");
        assert!(max_drift < 1e-3, "drift {max_drift}");
    }

    #[test]
    fn streamlines_stop_outside_domain() {
        let (nx, ny) = (4, 4);
        let vx = vec![1.0; nx * ny];
        let vy = vec![0.0; nx * ny];
        let lines = streamlines(&vx, &vy, nx, ny, &[[0.9, 0.5], [2.0, 0.5]], 0.1, 100);
        assert_eq!(lines[0].len(), 2);
        assert!((lines[0][1][0] - 1.0).abs() < 1e-12);
        assert!(lines[1].is_empty());
    }

    fn ramp_field() -> (Vec<f64>, [usize; 3]) {
        let dims = [3, 2, 4];
        let field = (0..3 * 2 * 4).map(|idx| idx as f64).collect();
        (field, dims)
    }

    #[test]
    fn section_z_matches_manual_indexing() {
        let (field, dims) = ramp_field();
        let s = section_z(&field, dims, 1).unwrap();
        let mut expected = Vec::new();
        for j in 0..2 {
            for i in 0..3 {
                expected.push(field[(2 + j) * 3 + i]);
            }
        }
        assert_eq!(s, expected);
        assert_eq!(s.len(), 3 * 2);
    }

    #[test]
    fn section_x_and_y_match_manual_indexing() {
        let (field, dims) = ramp_field();
        let sx = section_x(&field, dims, 1).unwrap();
        let mut expected_x = Vec::new();
        for k in 0..4 {
            for j in 0..2 {
                expected_x.push(field[(k * 2 + j) * 3 + 1]);
            }
        }
        assert_eq!(sx, expected_x);
        let sy = section_y(&field, dims, 0).unwrap();
        let mut expected_y = Vec::new();
        for k in 0..4 {
            for i in 0..3 {
                expected_y.push(field[k * 2 * 3 + i]);
            }
        }
        assert_eq!(sy, expected_y);
        assert_eq!(
            section(&field, dims, Axis::Z, 2).unwrap(),
            section_z(&field, dims, 2).unwrap()
        );
    }

    #[test]
    fn section_out_of_range_and_mismatch_errors() {
        let (field, dims) = ramp_field();
        assert_eq!(section_z(&field, dims, 4), Err(VizError::OutOfRange(4, 4)));
        assert_eq!(section_x(&field, dims, 3), Err(VizError::OutOfRange(3, 3)));
        assert!(matches!(
            section_z(&field[..10], dims, 0),
            Err(VizError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn uncertainty_alpha_extremes_and_zero_field() {
        assert_eq!(
            uncertainty_alpha(&[0.0, 1.0, 2.0, 4.0]),
            vec![0.0, 0.25, 0.5, 1.0]
        );
        let zero = uncertainty_alpha(&[0.0, 0.0, 0.0]);
        assert_eq!(zero, vec![0.0, 0.0, 0.0]);
        assert!(zero.iter().all(|v| !v.is_nan()));
        assert!(uncertainty_alpha(&[]).is_empty());
        let with_nan = uncertainty_alpha(&[f64::NAN, 2.0]);
        assert_eq!(with_nan, vec![0.0, 1.0]);
    }

    #[test]
    fn uncertainty_render_alpha_and_png_smoke() {
        let (nx, ny) = (4, 4);
        let mean: Vec<f64> = (0..16).map(|i| i as f64).collect();
        let mut std = vec![0.0; 16];
        std[15] = 3.0;
        std[0] = 1.5;
        let img = uncertainty_band_png(&mean, &std, nx, ny).unwrap();
        assert_eq!((img.width(), img.height()), (4, 4));
        // Max-std sample (i=3, j=3) lands top-right after the row flip.
        assert_eq!(img.pixel(3, 0)[3], 255);
        assert_eq!(img.pixel(0, 3)[3], 128);
        assert_eq!(img.pixel(1, 1)[3], 0);
        let bytes = encode_png(&img);
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let scaled =
            render_uncertainty_rgba(&mean, &std, nx, ny, &HeatmapOptions::new(8, 2)).unwrap();
        assert_eq!((scaled.width(), scaled.height()), (8, 2));
        assert!(matches!(
            uncertainty_band_png(&mean, &std[..3], nx, ny),
            Err(VizError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn grayscale_rgba_round_trip() {
        let img = to_grayscale_rgba(&[0.0, 0.5, 1.0, 2.0], 2, 2).unwrap();
        assert_eq!(img.pixel(0, 0), [0, 0, 0, 255]);
        assert_eq!(img.pixel(1, 0), [128, 128, 128, 255]);
        assert_eq!(img.pixel(0, 1), [255, 255, 255, 255]);
        assert_eq!(img.pixel(1, 1), [255, 255, 255, 255]);
        assert!(to_grayscale_rgba(&[0.0], 2, 2).is_err());
    }
}

// ---------------------------------------------------------------------------
// Video export (ffmpeg)
//
// Optional MP4 export built on the external `ffmpeg` binary, invoked
// through `std::process::Command` only. There is no ffmpeg dependency at
// compile time and none at link time: when the binary is absent every
// entry point here degrades cleanly to [`VideoError::FfmpegUnavailable`] (or a
// plain `false` from [`ffmpeg_available`]) instead of failing to run.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::png::write_png;

/// Why video encoding failed.
#[derive(Debug)]
pub enum VideoError {
    /// The frames or rate cannot make a video: no frames were supplied,
    /// the frame rate is not positive and finite, or (for
    /// [`encode_video_from_images`]) not every frame has the same size.
    DimensionMismatch(String),
    /// The `ffmpeg` binary was not found on `PATH`. This is the clean
    /// degradation result when ffmpeg is not installed.
    FfmpegUnavailable,
    /// ffmpeg ran but failed: it exited without success, or it exited
    /// cleanly yet left no (or an empty) output file behind.
    FfmpegFailed {
        /// Exit status of the ffmpeg process, as reported by
        /// [`std::process::ExitStatus`].
        status: String,
        /// Everything ffmpeg wrote to stderr, lossily decoded. ffmpeg
        /// reports its actual complaint (missing input, bad codec, ...)
        /// here, so this is the diagnostic to read first.
        stderr: String,
    },
    /// An underlying filesystem error (writing the concat list, the
    /// scratch PNGs, or a frame file that does not exist).
    Io(std::io::Error),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VideoError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            VideoError::FfmpegUnavailable => {
                write!(f, "ffmpeg is not available on PATH")
            }
            VideoError::FfmpegFailed { status, stderr } => {
                write!(f, "ffmpeg failed ({status}): {stderr}")
            }
            VideoError::Io(err) => write!(f, "io error: {err}"),
        }
    }
}

impl Error for VideoError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            VideoError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for VideoError {
    fn from(err: std::io::Error) -> Self {
        VideoError::Io(err)
    }
}

/// Whether a working `ffmpeg` binary is on `PATH`, probed by running
/// `ffmpeg -version` and checking for a successful exit. Any spawn
/// failure (not installed, not executable) counts as unavailable.
pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn validate_fps(fps: f64) -> Result<(), VideoError> {
    if fps.is_finite() && fps > 0.0 {
        Ok(())
    } else {
        Err(VideoError::DimensionMismatch(format!(
            "fps must be positive and finite, got {fps}"
        )))
    }
}

/// Encodes the image files at `frame_paths` (in order) into an MP4 at
/// `output` with an H.264 (`libx264`) video stream in `yuv420p` at
/// `crf 18`, played back at `fps` frames per second.
///
/// The frames are handed to ffmpeg with the concat demuxer: a temporary
/// list file written beside `output` names each frame (by absolute path)
/// plus a `duration 1/fps` directive, and the last frame is repeated so
/// its duration is honoured too. The list file is removed again whether
/// encoding succeeds or fails. Odd frame sizes are padded up to even
/// dimensions because `yuv420p` requires them. After a successful run
/// the output is verified to exist and be non-empty.
///
/// # Errors
///
/// [`VideoError::DimensionMismatch`] if `frame_paths` is empty or `fps`
/// is not positive and finite;
/// [`VideoError::FfmpegUnavailable`] if no `ffmpeg` binary is on `PATH`;
/// [`VideoError::FfmpegFailed`] if ffmpeg exits without success (its
/// stderr is captured in the error) or produces no output;
/// [`VideoError::Io`] if a frame file cannot be found or the concat
/// list cannot be written.
pub fn encode_video_mp4(
    frame_paths: &[PathBuf],
    fps: f64,
    output: impl AsRef<Path>,
) -> Result<(), VideoError> {
    if frame_paths.is_empty() {
        return Err(VideoError::DimensionMismatch(
            "no frames supplied for video encoding".to_string(),
        ));
    }
    validate_fps(fps)?;
    if !ffmpeg_available() {
        return Err(VideoError::FfmpegUnavailable);
    }

    // Resolve every frame up front: a missing frame is a plain io error
    // here rather than an opaque ffmpeg failure later, and absolute
    // paths keep the concat list unambiguous wherever it lives.
    let mut frames: Vec<PathBuf> = Vec::with_capacity(frame_paths.len());
    for path in frame_paths {
        fs::metadata(path)?;
        frames.push(fs::canonicalize(path)?);
    }

    let output = output.as_ref();
    let list_path = PathBuf::from(format!(
        "{}.concat-{}.txt",
        output.display(),
        std::process::id()
    ));
    let duration = 1.0 / fps;
    let mut list = String::new();
    for path in &frames {
        let shown = path.display().to_string().replace('\'', "'\\''");
        list.push_str(&format!("file '{shown}'\n"));
        list.push_str(&format!("duration {duration:.6}\n"));
    }
    // The concat demuxer ignores the duration of the very last file
    // unless it is listed again, so repeat the final frame.
    if let Some(last) = frames.last() {
        let shown = last.display().to_string().replace('\'', "'\\''");
        list.push_str(&format!("file '{shown}'\n"));
    }
    if let Err(err) = fs::write(&list_path, list) {
        let _ = fs::remove_file(&list_path);
        return Err(err.into());
    }

    let fps_text = format!("{fps}");
    let result = Command::new("ffmpeg")
        .args(["-y", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path)
        .args([
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-r",
        ])
        .arg(&fps_text)
        .arg(output)
        .stdin(Stdio::null())
        .output();
    let _ = fs::remove_file(&list_path);

    let finished = match result {
        Ok(finished) => finished,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(VideoError::FfmpegUnavailable);
        }
        Err(err) => return Err(err.into()),
    };
    let stderr = String::from_utf8_lossy(&finished.stderr).into_owned();
    if !finished.status.success() {
        return Err(VideoError::FfmpegFailed {
            status: finished.status.to_string(),
            stderr,
        });
    }
    match fs::metadata(output) {
        Ok(meta) if meta.len() > 0 => Ok(()),
        Ok(_) => Err(VideoError::FfmpegFailed {
            status: format!(
                "ffmpeg exited successfully ({}) but the output file is empty",
                finished.status
            ),
            stderr,
        }),
        Err(_) => Err(VideoError::FfmpegFailed {
            status: format!(
                "ffmpeg exited successfully ({}) but produced no output file",
                finished.status
            ),
            stderr,
        }),
    }
}

/// Encodes in-memory `frames` into an MP4 at `output` (see
/// [`encode_video_mp4`] for the codec and rate semantics): each frame is
/// first written as `frameNNNN.png` inside `scratch` (created if
/// needed) with [`write_png`], then the written files are encoded. The
/// scratch PNGs are left in place for the caller to inspect or reuse.
///
/// # Errors
///
/// [`VideoError::DimensionMismatch`] if `frames` is empty, `fps` is not
/// positive and finite, or the frames do not all share one size;
/// otherwise the errors of [`encode_video_mp4`] and [`write_png`].
pub fn encode_video_from_images(
    frames: &[RgbaImage],
    fps: f64,
    output: impl AsRef<Path>,
    scratch: impl AsRef<Path>,
) -> Result<(), VideoError> {
    if frames.is_empty() {
        return Err(VideoError::DimensionMismatch(
            "no frames supplied for video encoding".to_string(),
        ));
    }
    validate_fps(fps)?;
    let (width, height) = (frames[0].width(), frames[0].height());
    for (index, frame) in frames.iter().enumerate().skip(1) {
        if frame.width() != width || frame.height() != height {
            return Err(VideoError::DimensionMismatch(format!(
                "frame {index} is {}x{}, expected {width}x{height} like frame 0",
                frame.width(),
                frame.height()
            )));
        }
    }

    let scratch = scratch.as_ref();
    fs::create_dir_all(scratch)?;
    let mut paths: Vec<PathBuf> = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let path = scratch.join(format!("frame{index:04}.png"));
        write_png(frame, &path)?;
        paths.push(path);
    }
    encode_video_mp4(&paths, fps, output)
}

#[cfg(test)]
mod video_tests {
    use std::fs;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    use super::{VideoError, encode_video_from_images, encode_video_mp4, ffmpeg_available};
    use crate::png::RgbaImage;

    fn temp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("physis-viz-video-{name}-{}", std::process::id()))
    }

    fn gradient_frame(width: u32, height: u32, frame: u32) -> RgbaImage {
        let mut image = RgbaImage::new(width, height).unwrap();
        for y in 0..height {
            for x in 0..width {
                let r = (x * 255 / (width - 1) + frame * 23) % 256;
                let g = (y * 255 / (height - 1) + frame * 11) % 256;
                let b = (x + y + frame * 7) % 256;
                image.set(x, y, [r as u8, g as u8, b as u8, 255]);
            }
        }
        image
    }

    #[test]
    fn eight_gradient_frames_encode_to_mp4() {
        if !ffmpeg_available() {
            eprintln!("ffmpeg unavailable; skipping mp4 encode smoke test");
            return;
        }
        let dir = temp_dir("eight-frames");
        let _ = fs::remove_dir_all(&dir);
        let scratch = dir.join("frames");
        let output = dir.join("anim.mp4");
        let frames: Vec<RgbaImage> = (0..8).map(|i| gradient_frame(64, 48, i)).collect();
        encode_video_from_images(&frames, 8.0, &output, &scratch).unwrap();

        let meta = fs::metadata(&output).unwrap();
        eprintln!(
            "video test mp4: {} bytes at {}",
            meta.len(),
            output.display()
        );
        assert!(
            meta.len() > 1000,
            "mp4 of {} bytes is suspiciously small",
            meta.len()
        );
        for entry in fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".concat-"),
                "concat list left behind: {name}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_frames_slice_errors() {
        let dir = temp_dir("empty");
        let output = dir.join("empty.mp4");
        let no_paths: &[PathBuf] = &[];
        assert!(matches!(
            encode_video_mp4(no_paths, 24.0, &output),
            Err(VideoError::DimensionMismatch(_))
        ));
        assert!(matches!(
            encode_video_from_images(&[], 24.0, &output, &dir),
            Err(VideoError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn nonexistent_frame_path_errors() {
        let dir = temp_dir("missing");
        let missing = dir.join("does-not-exist.png");
        let output = dir.join("missing.mp4");
        let err = encode_video_mp4(&[missing], 24.0, &output);
        assert!(err.is_err(), "missing frame must error, got {err:?}");
        eprintln!("nonexistent frame error: {err:?}");
    }

    #[test]
    fn availability_matches_independent_probe() {
        let probe = Command::new("ffmpeg")
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        assert_eq!(ffmpeg_available(), probe);
    }

    #[test]
    fn invalid_fps_and_mismatched_frames_error() {
        let dir = temp_dir("invalid");
        let output = dir.join("invalid.mp4");
        let frame = gradient_frame(16, 16, 0);
        for fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    encode_video_from_images(std::slice::from_ref(&frame), fps, &output, &dir),
                    Err(VideoError::DimensionMismatch(_))
                ),
                "fps {fps} must be rejected"
            );
        }
        let other = RgbaImage::new(32, 16).unwrap();
        assert!(matches!(
            encode_video_from_images(&[frame, other], 24.0, &output, &dir),
            Err(VideoError::DimensionMismatch(_))
        ));
    }
}
