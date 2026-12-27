//! Colour-mapped PNG snapshots of a scalar field.
//!
//! The ramp is a fixed five-stop approximation of *inferno*, chosen because it
//! is perceptually ordered and keeps its low end distinguishable from the black
//! background of most viewers:
//!
//! | Position | sRGB |
//! | --- | --- |
//! | 0.00 | `(13, 8, 135)` |
//! | 0.25 | `(84, 2, 163)` |
//! | 0.50 | `(187, 55, 84)` |
//! | 0.75 | `(249, 142, 8)` |
//! | 1.00 | `(252, 255, 164)` |
//!
//! Colours between stops are linearly interpolated in sRGB and rounded to the
//! nearest byte. The field's minimum maps to 0 and its maximum to 1; a
//! constant field maps to 0.5. Non-finite samples are transparent.
//!
//! Rasterisation is nearest-neighbour with no smoothing, so a pixel's colour
//! is always exactly one sample's colour. Rows are flipped so that increasing
//! `y` in the field points up the image, matching how an image viewer presents
//! a plot.

use physis_discir::Scalar2D;

use crate::png::{PngError, RgbaImage};

/// The five control colours of the ramp, as `(position, sRGB)`.
pub const RAMP: [(f64, [u8; 3]); 5] = [
    (0.0, [13, 8, 135]),
    (0.25, [84, 2, 163]),
    (0.5, [187, 55, 84]),
    (0.75, [249, 142, 8]),
    (1.0, [252, 255, 164]),
];

/// Pixel size and optional colour range for a heatmap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatmapOptions {
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Fixed `(min, max)` colour range; `None` derives it from the field.
    pub range: Option<(f64, f64)>,
}

impl HeatmapOptions {
    /// Options for a `width × height` image with an automatic colour range.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            range: None,
        }
    }

    /// Pins the colour range so several snapshots share a scale.
    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        self.range = Some((min, max));
        self
    }
}

/// Colour for a normalised position `t` on the ramp.
///
/// Values outside `[0, 1]` clamp to the end stops; `NaN` maps to 0.5.
pub fn ramp_color(t: f64) -> [u8; 4] {
    let t = if t.is_nan() { 0.5 } else { t.clamp(0.0, 1.0) };
    let mut lower = RAMP[0];
    for stop in RAMP {
        if t <= stop.0 {
            let span = stop.0 - lower.0;
            let f = if span > 0.0 {
                (t - lower.0) / span
            } else {
                0.0
            };
            return [
                mix(lower.1[0], stop.1[0], f),
                mix(lower.1[1], stop.1[1], f),
                mix(lower.1[2], stop.1[2], f),
                255,
            ];
        }
        lower = stop;
    }
    let last = RAMP[RAMP.len() - 1].1;
    [last[0], last[1], last[2], 255]
}

fn mix(a: u8, b: u8, f: f64) -> u8 {
    let value = f64::from(a) + (f64::from(b) - f64::from(a)) * f;
    value.round().clamp(0.0, 255.0) as u8
}

/// Renders `field` to an RGBA image, nearest-neighbour scaled to the options.
///
/// # Errors
///
/// Rejects zero dimensions and rasters too large to address.
pub fn render_heatmap(field: &Scalar2D, options: &HeatmapOptions) -> Result<RgbaImage, PngError> {
    let mut image = RgbaImage::new(options.width, options.height)?;
    let (nx, ny) = field.extents();
    let (min, max) = options.range.unwrap_or_else(|| field_range(field));
    // Halve opposite extreme bounds before subtracting to avoid an infinite span.
    let scale = if (max - min).is_infinite() { 0.5 } else { 1.0 };
    let min = min * scale;
    let span = max * scale - min;

    // Map pixel centres onto the source grid, including when downsampling.
    let sample = |pixel: u32, pixels: u32, samples: usize| {
        ((2 * u64::from(pixel) + 1) * samples as u64 / (2 * u64::from(pixels))) as usize
    };
    for py in 0..options.height {
        let j = sample(options.height - 1 - py, options.height, ny);
        for px in 0..options.width {
            let i = sample(px, options.width, nx);
            let value = field.value(i as isize, j as isize);
            let color = if value.is_finite() && span > 0.0 && span.is_finite() {
                ramp_color((value * scale - min) / span)
            } else if value.is_finite() {
                ramp_color(0.5)
            } else {
                [0, 0, 0, 0]
            };
            image.set(px, py, color);
        }
    }
    Ok(image)
}

fn field_range(field: &Scalar2D) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for (i, j) in field.cells() {
        let value = field.value(i as isize, j as isize);
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
        }
    }
    if min > max { (0.0, 0.0) } else { (min, max) }
}

#[cfg(test)]
mod tests {
    use super::{HeatmapOptions, RAMP, ramp_color, render_heatmap};
    use physis_discir::{Grid2D, Location, Scalar2D};

    #[test]
    fn ramp_hits_its_stops() {
        for (position, color) in RAMP {
            assert_eq!(ramp_color(position), [color[0], color[1], color[2], 255]);
        }
        assert_eq!(ramp_color(-1.0), ramp_color(0.0));
        assert_eq!(ramp_color(2.0), ramp_color(1.0));
        assert_eq!(ramp_color(f64::NAN), ramp_color(0.5));
    }

    #[test]
    fn known_value_lands_on_expected_pixel() {
        let grid = Grid2D::new(0.0, 0.0, 3.0, 1.0, 3, 1).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, 0.0);
        field.set_value(1, 0, 1.0);
        field.set_value(2, 0, 2.0);

        let image = render_heatmap(&field, &HeatmapOptions::new(3, 1)).unwrap();
        assert_eq!(image.width(), 3);
        assert_eq!(image.height(), 1);
        assert_eq!(image.pixel(0, 0), [13, 8, 135, 255]);
        assert_eq!(image.pixel(1, 0), [187, 55, 84, 255]);
        assert_eq!(image.pixel(2, 0), [252, 255, 164, 255]);
    }

    #[test]
    fn downsample_uses_pixel_centres_and_handles_extreme_finite_ranges() {
        let grid = Grid2D::new(0.0, 0.0, 3.0, 1.0, 3, 1).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, -f64::MAX);
        field.set_value(1, 0, 0.0);
        field.set_value(2, 0, f64::MAX);

        let two = render_heatmap(&field, &HeatmapOptions::new(2, 1)).unwrap();
        assert_eq!(two.pixel(0, 0), ramp_color(0.0));
        assert_eq!(two.pixel(1, 0), ramp_color(1.0));
        let one = render_heatmap(&field, &HeatmapOptions::new(1, 1)).unwrap();
        assert_eq!(one.pixel(0, 0), ramp_color(0.5));
    }

    #[test]
    fn rows_are_flipped_so_y_points_up() {
        let grid = Grid2D::new(0.0, 0.0, 1.0, 2.0, 1, 2).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, 0.0);
        field.set_value(0, 1, 1.0);

        let image = render_heatmap(&field, &HeatmapOptions::new(1, 2)).unwrap();
        assert_eq!(image.pixel(0, 0), [252, 255, 164, 255]);
        assert_eq!(image.pixel(0, 1), [13, 8, 135, 255]);
    }

    #[test]
    fn fixed_range_clamps_outside_values() {
        let grid = Grid2D::square(1.0, 2).unwrap();
        let field = Scalar2D::from_fn(grid, Location::Cell, |x, _| x);
        let image =
            render_heatmap(&field, &HeatmapOptions::new(2, 2).with_range(0.0, 10.0)).unwrap();
        assert_eq!(image.pixel(0, 0), ramp_color(0.025));
        assert_eq!(image.pixel(1, 1), ramp_color(0.075));
    }

    #[test]
    fn zero_size_is_rejected() {
        let field = Scalar2D::cell(Grid2D::square(1.0, 2).unwrap());
        assert!(render_heatmap(&field, &HeatmapOptions::new(0, 4)).is_err());
    }
}
