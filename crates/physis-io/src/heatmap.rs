//! Colour-mapped PNG snapshots of a scalar field.
//!
//! The ramp is the canonical 256-entry *inferno* table (RGB in sRGB), from
//! the matplotlib "mpl-colormaps" data released under CC0:
//! <https://github.com/BIDS/colormap/blob/master/colormaps.py> (the same
//! table as `matplotlib._cm_listed._inferno_data`). The table is stored as
//! the sRGB bytes written to the PNG (`round(255 * value)`): the low end is
//! near-black `(0, 0, 4)` and the high end pale yellow `(252, 255, 164)`.
//! It replaces the earlier five-stop plasma/inferno hybrid.
//!
//! A value maps linearly from the colour range to the table index
//! `round(t * 255)`, so the minimum maps to entry 0 and the maximum to 255.
//! A constant field (or a zero-width range) maps to the middle of the ramp,
//! and non-finite samples are transparent (alpha 0).
//!
//! Resampling defaults to [`Sampling::Auto`]: when the requested image is
//! smaller than the grid along either axis, each output pixel is the
//! area-weighted mean of the source cells it covers (finite cells only),
//! which suppresses aliasing on minification; otherwise samples are taken
//! at pixel centres. [`Sampling::Nearest`] and [`Sampling::AreaAverage`]
//! force either behaviour.
//!
//! [`render_heatmap_figure`] adds the legend used by the CLI: the field is
//! fitted into the canvas at its physical aspect ratio (`dx * nx` by
//! `dy * ny`, transparent padding, never stretched), the axes are labelled
//! with physical grid coordinates, the field name is the title, and an
//! inferno colourbar is labelled with the range minimum, midpoint and
//! maximum. Canvases too small for readable labels fall back to a plain
//! aspect-fitted heatmap.

use physis_discir::Scalar2D;

use crate::png::{PngError, RgbaImage};

/// Canonical 256-entry inferno LUT as sRGB bytes (CC0; see module docs).
pub const INFERNO: [[u8; 3]; 256] = [
    [0, 0, 4],
    [1, 0, 5],
    [1, 1, 6],
    [1, 1, 8],
    [2, 1, 10],
    [2, 2, 12],
    [2, 2, 14],
    [3, 2, 16],
    [4, 3, 18],
    [4, 3, 20],
    [5, 4, 23],
    [6, 4, 25],
    [7, 5, 27],
    [8, 5, 29],
    [9, 6, 31],
    [10, 7, 34],
    [11, 7, 36],
    [12, 8, 38],
    [13, 8, 41],
    [14, 9, 43],
    [16, 9, 45],
    [17, 10, 48],
    [18, 10, 50],
    [20, 11, 52],
    [21, 11, 55],
    [22, 11, 57],
    [24, 12, 60],
    [25, 12, 62],
    [27, 12, 65],
    [28, 12, 67],
    [30, 12, 69],
    [31, 12, 72],
    [33, 12, 74],
    [35, 12, 76],
    [36, 12, 79],
    [38, 12, 81],
    [40, 11, 83],
    [41, 11, 85],
    [43, 11, 87],
    [45, 11, 89],
    [47, 10, 91],
    [49, 10, 92],
    [50, 10, 94],
    [52, 10, 95],
    [54, 9, 97],
    [56, 9, 98],
    [57, 9, 99],
    [59, 9, 100],
    [61, 9, 101],
    [62, 9, 102],
    [64, 10, 103],
    [66, 10, 104],
    [68, 10, 104],
    [69, 10, 105],
    [71, 11, 106],
    [73, 11, 106],
    [74, 12, 107],
    [76, 12, 107],
    [77, 13, 108],
    [79, 13, 108],
    [81, 14, 108],
    [82, 14, 109],
    [84, 15, 109],
    [85, 15, 109],
    [87, 16, 110],
    [89, 16, 110],
    [90, 17, 110],
    [92, 18, 110],
    [93, 18, 110],
    [95, 19, 110],
    [97, 19, 110],
    [98, 20, 110],
    [100, 21, 110],
    [101, 21, 110],
    [103, 22, 110],
    [105, 22, 110],
    [106, 23, 110],
    [108, 24, 110],
    [109, 24, 110],
    [111, 25, 110],
    [113, 25, 110],
    [114, 26, 110],
    [116, 26, 110],
    [117, 27, 110],
    [119, 28, 109],
    [120, 28, 109],
    [122, 29, 109],
    [124, 29, 109],
    [125, 30, 109],
    [127, 30, 108],
    [128, 31, 108],
    [130, 32, 108],
    [132, 32, 107],
    [133, 33, 107],
    [135, 33, 107],
    [136, 34, 106],
    [138, 34, 106],
    [140, 35, 105],
    [141, 35, 105],
    [143, 36, 105],
    [144, 37, 104],
    [146, 37, 104],
    [147, 38, 103],
    [149, 38, 103],
    [151, 39, 102],
    [152, 39, 102],
    [154, 40, 101],
    [155, 41, 100],
    [157, 41, 100],
    [159, 42, 99],
    [160, 42, 99],
    [162, 43, 98],
    [163, 44, 97],
    [165, 44, 96],
    [166, 45, 96],
    [168, 46, 95],
    [169, 46, 94],
    [171, 47, 94],
    [173, 48, 93],
    [174, 48, 92],
    [176, 49, 91],
    [177, 50, 90],
    [179, 50, 90],
    [180, 51, 89],
    [182, 52, 88],
    [183, 53, 87],
    [185, 53, 86],
    [186, 54, 85],
    [188, 55, 84],
    [189, 56, 83],
    [191, 57, 82],
    [192, 58, 81],
    [193, 58, 80],
    [195, 59, 79],
    [196, 60, 78],
    [198, 61, 77],
    [199, 62, 76],
    [200, 63, 75],
    [202, 64, 74],
    [203, 65, 73],
    [204, 66, 72],
    [206, 67, 71],
    [207, 68, 70],
    [208, 69, 69],
    [210, 70, 68],
    [211, 71, 67],
    [212, 72, 66],
    [213, 74, 65],
    [215, 75, 63],
    [216, 76, 62],
    [217, 77, 61],
    [218, 78, 60],
    [219, 80, 59],
    [221, 81, 58],
    [222, 82, 56],
    [223, 83, 55],
    [224, 85, 54],
    [225, 86, 53],
    [226, 87, 52],
    [227, 89, 51],
    [228, 90, 49],
    [229, 92, 48],
    [230, 93, 47],
    [231, 94, 46],
    [232, 96, 45],
    [233, 97, 43],
    [234, 99, 42],
    [235, 100, 41],
    [235, 102, 40],
    [236, 103, 38],
    [237, 105, 37],
    [238, 106, 36],
    [239, 108, 35],
    [239, 110, 33],
    [240, 111, 32],
    [241, 113, 31],
    [241, 115, 29],
    [242, 116, 28],
    [243, 118, 27],
    [243, 120, 25],
    [244, 121, 24],
    [245, 123, 23],
    [245, 125, 21],
    [246, 126, 20],
    [246, 128, 19],
    [247, 130, 18],
    [247, 132, 16],
    [248, 133, 15],
    [248, 135, 14],
    [248, 137, 12],
    [249, 139, 11],
    [249, 140, 10],
    [249, 142, 9],
    [250, 144, 8],
    [250, 146, 7],
    [250, 148, 7],
    [251, 150, 6],
    [251, 151, 6],
    [251, 153, 6],
    [251, 155, 6],
    [251, 157, 7],
    [252, 159, 7],
    [252, 161, 8],
    [252, 163, 9],
    [252, 165, 10],
    [252, 166, 12],
    [252, 168, 13],
    [252, 170, 15],
    [252, 172, 17],
    [252, 174, 18],
    [252, 176, 20],
    [252, 178, 22],
    [252, 180, 24],
    [251, 182, 26],
    [251, 184, 29],
    [251, 186, 31],
    [251, 188, 33],
    [251, 190, 35],
    [250, 192, 38],
    [250, 194, 40],
    [250, 196, 42],
    [250, 198, 45],
    [249, 199, 47],
    [249, 201, 50],
    [249, 203, 53],
    [248, 205, 55],
    [248, 207, 58],
    [247, 209, 61],
    [247, 211, 64],
    [246, 213, 67],
    [246, 215, 70],
    [245, 217, 73],
    [245, 219, 76],
    [244, 221, 79],
    [244, 223, 83],
    [244, 225, 86],
    [243, 227, 90],
    [243, 229, 93],
    [242, 230, 97],
    [242, 232, 101],
    [242, 234, 105],
    [241, 236, 109],
    [241, 237, 113],
    [241, 239, 117],
    [241, 241, 121],
    [242, 242, 125],
    [242, 244, 130],
    [243, 245, 134],
    [243, 246, 138],
    [244, 248, 142],
    [245, 249, 146],
    [246, 250, 150],
    [248, 251, 154],
    [249, 252, 157],
    [250, 253, 161],
    [252, 255, 164],
];

/// Backwards-compatible name for the ramp table (now the full 256 entries).
pub const RAMP: [[u8; 3]; 256] = INFERNO;

/// How source samples are mapped onto output pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sampling {
    /// Area-average when minifying, nearest-neighbour otherwise (default).
    #[default]
    Auto,
    /// Nearest-neighbour sampling at pixel centres only.
    Nearest,
    /// Area-weighted average of the source cells under every output pixel.
    AreaAverage,
}

/// Pixel size, colour range and resampling for a heatmap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatmapOptions {
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Fixed `(min, max)` colour range; `None` derives it from the field.
    pub range: Option<(f64, f64)>,
    /// Resampling strategy; defaults to [`Sampling::Auto`].
    pub sampling: Sampling,
}

impl HeatmapOptions {
    /// Options for a `width × height` image with an automatic colour range
    /// and automatic resampling.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            range: None,
            sampling: Sampling::Auto,
        }
    }

    /// Pins the colour range so several snapshots share a scale.
    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        self.range = Some((min, max));
        self
    }

    /// Overrides how samples are resampled.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }
}

/// Colour for a normalised position `t` on the inferno ramp.
///
/// Values outside `[0, 1]` clamp to the end entries; `NaN` maps to 0.5.
pub fn ramp_color(t: f64) -> [u8; 4] {
    let t = if t.is_nan() { 0.5 } else { t.clamp(0.0, 1.0) };
    let index = (t * 255.0).round() as usize;
    let rgb = INFERNO[index.min(255)];
    [rgb[0], rgb[1], rgb[2], 255]
}

/// Maps values in a fixed range onto the ramp.
#[derive(Clone, Copy, Debug)]
struct Mapping {
    low: f64,
    scale: f64,
    span: f64,
}

impl Mapping {
    fn new(min: f64, max: f64) -> Self {
        // Halve opposite extreme bounds before subtracting to avoid an infinite span.
        let scale = if (max - min).is_infinite() { 0.5 } else { 1.0 };
        let low = min * scale;
        let high = max * scale;
        Self {
            low,
            scale,
            span: high - low,
        }
    }

    fn color(&self, value: f64) -> [u8; 4] {
        if !value.is_finite() {
            return [0, 0, 0, 0];
        }
        if self.span.is_finite() && self.span > 0.0 {
            ramp_color((value * self.scale - self.low) / self.span)
        } else {
            // Constant field or non-finite range: middle of the ramp, not the low end.
            ramp_color(0.5)
        }
    }
}

pub(crate) fn nearest_index(pixel: u32, pixels: u32, samples: usize) -> usize {
    ((2 * u64::from(pixel) + 1) * samples as u64 / (2 * u64::from(pixels))) as usize
}

/// Whether `render_heatmap` would area-average for these sizes and options.
pub(crate) fn auto_is_area(
    sampling: Sampling,
    width: u32,
    height: u32,
    nx: usize,
    ny: usize,
) -> bool {
    match sampling {
        Sampling::Auto => width < nx as u32 || height < ny as u32,
        Sampling::Nearest => false,
        Sampling::AreaAverage => true,
    }
}

/// Nearest-neighbour sample for image pixel `(px, py)`, with row 0 at +y.
fn nearest_value(
    field: &Scalar2D,
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    nx: usize,
    ny: usize,
) -> f64 {
    let i = nearest_index(px, width, nx).min(nx - 1);
    let j = nearest_index(height - 1 - py, height, ny).min(ny - 1);
    field.value(i as isize, j as isize)
}

/// Area-weighted mean of the source cells under output pixel `(px, py)`.
///
/// Non-finite cells are skipped; `None` means no finite cell overlapped the
/// pixel, which renders transparent.
fn area_average_with(
    nx: usize,
    ny: usize,
    width: u32,
    height: u32,
    px: u32,
    py: u32,
    mut value_at: impl FnMut(usize, usize) -> f64,
) -> Option<f64> {
    let x0 = f64::from(px) * nx as f64 / f64::from(width);
    let x1 = (f64::from(px) + 1.0) * nx as f64 / f64::from(width);
    let y0 = f64::from(height - 1 - py) * ny as f64 / f64::from(height);
    let y1 = f64::from(height - py) * ny as f64 / f64::from(height);
    let i_start = (x0.floor() as isize).max(0) as usize;
    let i_end = (x1.ceil() as isize).min(nx as isize) as usize;
    let j_start = (y0.floor() as isize).max(0) as usize;
    let j_end = (y1.ceil() as isize).min(ny as isize) as usize;
    // Accumulate a weighted mean in units of the largest magnitude seen so far;
    // this keeps the running mean finite for ranges like [-f64::MAX, f64::MAX].
    let mut scale = 0.0f64;
    let mut mean = 0.0f64;
    let mut weight = 0.0f64;
    for j in j_start..j_end {
        let overlap_y = (y1.min((j + 1) as f64) - y0.max(j as f64)).max(0.0);
        if overlap_y <= 0.0 {
            continue;
        }
        for i in i_start..i_end {
            let overlap_x = (x1.min((i + 1) as f64) - x0.max(i as f64)).max(0.0);
            let w = overlap_x * overlap_y;
            if w <= 0.0 {
                continue;
            }
            let value = value_at(i, j);
            if !value.is_finite() {
                continue;
            }
            let magnitude = value.abs();
            if magnitude > scale {
                if scale > 0.0 {
                    mean *= scale / magnitude;
                }
                scale = magnitude;
            }
            let normalized = if scale > 0.0 { value / scale } else { 0.0 };
            weight += w;
            mean += (normalized - mean) * w / weight;
        }
    }
    (weight > 0.0).then_some(mean * scale)
}

fn area_average(
    field: &Scalar2D,
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    nx: usize,
    ny: usize,
) -> Option<f64> {
    area_average_with(nx, ny, width, height, px, py, |i, j| {
        field.value(i as isize, j as isize)
    })
}

/// Area average of a row-major `(nx, ny)` slice for one output pixel; used by
/// the uncertainty overlay so its alpha resamples like the mean image.
pub(crate) fn area_average_slice(
    values: &[f64],
    nx: usize,
    ny: usize,
    width: u32,
    height: u32,
    px: u32,
    py: u32,
) -> Option<f64> {
    area_average_with(nx, ny, width, height, px, py, |i, j| values[j * nx + i])
}

/// Renders `field` to an RGBA image of the options' size.
///
/// Non-finite samples are transparent; constant fields map to the ramp
/// midpoint. See the module docs for resampling and the colour mapping.
///
/// # Errors
///
/// Rejects zero dimensions and rasters too large to address.
pub fn render_heatmap(field: &Scalar2D, options: &HeatmapOptions) -> Result<RgbaImage, PngError> {
    let mut image = RgbaImage::new(options.width, options.height)?;
    let (nx, ny) = field.extents();
    let (min, max) = options.range.unwrap_or_else(|| field_range(field));
    let mapping = Mapping::new(min, max);
    let area = auto_is_area(options.sampling, options.width, options.height, nx, ny);
    for py in 0..options.height {
        for px in 0..options.width {
            let value = if area {
                area_average(field, px, py, options.width, options.height, nx, ny)
            } else {
                Some(nearest_value(
                    field,
                    px,
                    py,
                    options.width,
                    options.height,
                    nx,
                    ny,
                ))
            };
            let color = match value {
                Some(value) => mapping.color(value),
                None => [0, 0, 0, 0],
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

// ---------------------------------------------------------------------------
// Figure rendering: physical-aspect fit, axes, title and colourbar
// ---------------------------------------------------------------------------

/// Options for [`render_heatmap_figure`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FigureOptions<'a> {
    /// Outer canvas size; `None` picks 512 px along the longer plot axis plus
    /// margins for the legend.
    pub size: Option<(u32, u32)>,
    /// Title printed above the plot (the field name).
    pub title: &'a str,
    /// Fixed `(min, max)` colour range; `None` derives it from the field.
    pub range: Option<(f64, f64)>,
    /// Resampling strategy used for the plot.
    pub sampling: Sampling,
}

impl<'a> FigureOptions<'a> {
    /// Default figure options with a title and automatic size/range.
    pub fn new(title: &'a str) -> Self {
        Self {
            size: None,
            title,
            range: None,
            sampling: Sampling::Auto,
        }
    }

    /// Fixes the outer canvas size in pixels.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width, height));
        self
    }

    /// Pins the colour range.
    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        self.range = Some((min, max));
        self
    }

    /// Overrides the resampling strategy.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }
}

const TEXT: [u8; 4] = [228, 238, 250, 255];
const FRAME: [u8; 4] = [150, 170, 192, 255];
const PLOT_LONG_EDGE: f64 = 512.0;
const COLORBAR_WIDTH: u32 = 12;

/// 5×7 bitmap glyphs (five bits per row, bit 4 is the leftmost column).
const GLYPHS: &[(char, [u8; 7])] = &[
    (
        ' ',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        '0',
        [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
    ),
    (
        '1',
        [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        '2',
        [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
    ),
    (
        '3',
        [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        '4',
        [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
    ),
    (
        '5',
        [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        '6',
        [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '7',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
    ),
    (
        '8',
        [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '9',
        [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
    ),
    (
        'A',
        [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'B',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        'C',
        [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
    ),
    (
        'D',
        [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
    ),
    (
        'E',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'F',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'G',
        [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'H',
        [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'I',
        [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        'J',
        [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
    ),
    (
        'K',
        [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'L',
        [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'M',
        [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'N',
        [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
    ),
    (
        'O',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'P',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'Q',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
    ),
    (
        'R',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'S',
        [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        'T',
        [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'U',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'V',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
    ),
    (
        'W',
        [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
    ),
    (
        'X',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
    ),
    (
        'Y',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'Z',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        '.',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110,
        ],
    ),
    (
        '-',
        [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        '+',
        [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
    ),
    (
        '/',
        [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
    ),
    (
        '%',
        [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
    ),
    (
        '(',
        [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
    ),
    (
        ')',
        [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
    ),
    (
        ':',
        [
            0b00000, 0b00110, 0b00110, 0b00000, 0b00110, 0b00110, 0b00000,
        ],
    ),
    (
        '_',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
    ),
    (
        '^',
        [
            0b00100, 0b01010, 0b10001, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        ',',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000,
        ],
    ),
];

fn glyph_rows(character: char) -> [u8; 7] {
    let upper = character.to_ascii_uppercase();
    GLYPHS
        .iter()
        .find(|(candidate, _)| *candidate == upper)
        .map(|(_, rows)| *rows)
        .unwrap_or([0; 7])
}

fn text_width(text: &str, scale: u32) -> u32 {
    let count = text.chars().count() as u32;
    if count == 0 {
        0
    } else {
        count * 5 * scale + (count - 1) * scale
    }
}

fn draw_text(image: &mut RgbaImage, x: i32, y: i32, text: &str, color: [u8; 4], scale: u32) {
    let mut cursor = x;
    for character in text.chars() {
        let rows = glyph_rows(character);
        for (row, bits) in rows.iter().enumerate() {
            for column in 0..5u32 {
                if bits & (1 << (4 - column)) != 0 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = cursor + (column * scale + dx) as i32;
                            let py = y + (row as u32 * scale + dy) as i32;
                            if px >= 0
                                && py >= 0
                                && (px as u32) < image.width()
                                && (py as u32) < image.height()
                            {
                                image.set(px as u32, py as u32, color);
                            }
                        }
                    }
                }
            }
        }
        cursor += (6 * scale) as i32;
    }
}

fn draw_rect_outline(image: &mut RgbaImage, rect: Rect, color: [u8; 4]) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    for x in rect.x..rect.x + rect.w {
        image.set(x, rect.y, color);
        image.set(x, rect.y + rect.h - 1, color);
    }
    for y in rect.y..rect.y + rect.h {
        image.set(rect.x, y, color);
        image.set(rect.x + rect.w - 1, y, color);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

fn fit_rect(area: Rect, aspect: f64) -> Rect {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let area_aspect = f64::from(area.w) / f64::from(area.h);
    let (w, h) = if area_aspect > aspect {
        let h = area.h;
        let w = ((f64::from(h) * aspect).round() as u32).clamp(1, area.w);
        (w, h)
    } else {
        let w = area.w;
        let h = ((f64::from(w) / aspect).round() as u32).clamp(1, area.h);
        (w, h)
    };
    Rect {
        x: area.x + (area.w - w) / 2,
        y: area.y + (area.h - h) / 2,
        w,
        h,
    }
}

fn format_number(value: f64) -> String {
    if !value.is_finite() {
        return "NAN".to_owned();
    }
    if value == 0.0 {
        return "0".to_owned();
    }
    let magnitude = value.abs();
    if magnitude >= 1.0e6 || magnitude < 1.0e-3 {
        format!("{value:.2E}")
    } else {
        let text = format!("{value:.4}");
        let trimmed = text.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

struct Legend {
    colorbar: [String; 3],
    x_ticks: [(u32, String); 3],
    y_ticks: [(u32, String); 3],
    y_label_width: u32,
    colorbar_label_width: u32,
}

fn legend_for(field: &Scalar2D, options: &FigureOptions<'_>) -> Legend {
    let (min, max) = options.range.unwrap_or_else(|| field_range(field));
    let middle = min * 0.5 + max * 0.5;
    let colorbar = [
        format_number(min),
        format_number(middle),
        format_number(max),
    ];
    let grid = field.grid();
    let (nx, ny) = field.extents();
    let extent_x = grid.dx() * nx as f64;
    let extent_y = grid.dy() * ny as f64;
    let origin = grid.origin();
    let mut x_ticks = [
        (0u32, String::new()),
        (0, String::new()),
        (0, String::new()),
    ];
    let mut y_ticks = x_ticks.clone();
    for index in 0..3 {
        let fraction = index as f64 / 2.0;
        x_ticks[index].1 = format_number(origin[0] + extent_x * fraction);
        y_ticks[index].1 = format_number(origin[1] + extent_y * fraction);
    }
    let y_label_width = y_ticks
        .iter()
        .map(|(_, label)| text_width(label, 1))
        .max()
        .unwrap_or(0);
    let colorbar_label_width = colorbar
        .iter()
        .map(|label| text_width(label, 1))
        .max()
        .unwrap_or(0);
    Legend {
        colorbar,
        x_ticks,
        y_ticks,
        y_label_width,
        colorbar_label_width,
    }
}

fn figure_margins(legend: &Legend, titled: bool) -> (u32, u32, u32, u32) {
    let left = legend.y_label_width + 12;
    let right = 6 + COLORBAR_WIDTH + 4 + legend.colorbar_label_width + 8;
    let top = if titled { 28 } else { 8 };
    let bottom = 24;
    (left, right, top, bottom)
}

fn default_plot_size(aspect: f64) -> (u32, u32) {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    if aspect >= 1.0 {
        let width = PLOT_LONG_EDGE;
        let height = (PLOT_LONG_EDGE / aspect).round().max(1.0);
        (width as u32, height as u32)
    } else {
        let width = (PLOT_LONG_EDGE * aspect).round().max(1.0);
        (width as u32, PLOT_LONG_EDGE as u32)
    }
}

fn blit_heatmap(
    image: &mut RgbaImage,
    field: &Scalar2D,
    rect: Rect,
    options: &FigureOptions<'_>,
) -> Result<(), PngError> {
    let mut heatmap = HeatmapOptions::new(rect.w, rect.h).with_sampling(options.sampling);
    if let Some((min, max)) = options.range {
        heatmap = heatmap.with_range(min, max);
    }
    let plain = render_heatmap(field, &heatmap)?;
    for y in 0..rect.h {
        for x in 0..rect.w {
            let color = plain.pixel(x, y);
            if color[3] != 0 {
                image.set(rect.x + x, rect.y + y, color);
            }
        }
    }
    Ok(())
}

/// Renders a field with physical-aspect fit, axes, title and a labelled
/// inferno colourbar.
///
/// The plot occupies the largest rectangle of the canvas with the field's
/// physical aspect ratio (`dx * nx / (dy * ny)`); any leftover space is
/// transparent padding. Axis ticks are physical grid coordinates. The
/// colourbar runs from the range minimum (bottom) to maximum (top) and is
/// labelled with the minimum, midpoint and maximum values; the field name
/// is the title. If the requested canvas is too small for the legend, the
/// result is a plain aspect-fitted heatmap.
///
/// # Errors
///
/// Rejects zero dimensions and rasters too large to address.
pub fn render_heatmap_figure(
    field: &Scalar2D,
    options: &FigureOptions<'_>,
) -> Result<RgbaImage, PngError> {
    let (nx, ny) = field.extents();
    let grid = field.grid();
    let extent_x = grid.dx() * nx as f64;
    let extent_y = grid.dy() * ny as f64;
    let aspect = if extent_x.is_finite() && extent_y.is_finite() && extent_y > 0.0 {
        extent_x / extent_y
    } else {
        1.0
    };
    let legend = legend_for(field, options);
    let titled = !options.title.trim().is_empty();
    let (left, right, top, bottom) = figure_margins(&legend, titled);
    let (width, height) = match options.size {
        Some((width, height)) => (width, height),
        None => {
            let (plot_w, plot_h) = default_plot_size(aspect);
            (plot_w + left + right, plot_h + top + bottom)
        }
    };
    let mut image = RgbaImage::new(width, height)?;
    let can_annotate = width >= left + right + 48 && height >= top + bottom + 32;
    if !can_annotate {
        // Small canvas: aspect-fitted field with transparent padding, no legend.
        let fit = fit_rect(
            Rect {
                x: 0,
                y: 0,
                w: width,
                h: height,
            },
            aspect,
        );
        blit_heatmap(&mut image, field, fit, options)?;
        return Ok(image);
    }
    let area = Rect {
        x: left,
        y: top,
        w: width - left - right,
        h: height - top - bottom,
    };
    let fit = fit_rect(area, aspect);
    blit_heatmap(&mut image, field, fit, options)?;
    draw_rect_outline(&mut image, fit, FRAME);

    // Physical-coordinate axes: three ticks at the start, middle and end.
    for (index, (_, label)) in legend.x_ticks.iter().enumerate() {
        let fraction = index as f64 / 2.0;
        let px = fit.x + (fraction * f64::from(fit.w - 1)).round() as u32;
        for dy in 1..=3 {
            image.set(px, fit.y + fit.h - 1 + dy, FRAME);
        }
        let label_width = text_width(label, 1) as i32;
        let tx = (px as i32 - label_width / 2).clamp(0, (width as i32 - label_width).max(0));
        draw_text(&mut image, tx, (fit.y + fit.h + 6) as i32, label, TEXT, 1);
    }
    for (index, (_, label)) in legend.y_ticks.iter().enumerate() {
        let fraction = index as f64 / 2.0;
        let py = fit.y + (fit.h - 1) - (fraction * f64::from(fit.h - 1)).round() as u32;
        for dx in 1..=3 {
            let x = fit.x.saturating_sub(dx);
            image.set(x, py, FRAME);
        }
        let label_width = text_width(label, 1) as i32;
        let tx = (fit.x as i32 - 6 - label_width).max(0);
        let ty = (py as i32 - 3).clamp(0, (height as i32 - 7).max(0));
        draw_text(&mut image, tx, ty, label, TEXT, 1);
    }

    // Colourbar on the right, min at the bottom and max at the top.
    let bar = Rect {
        x: width - right + 6,
        y: fit.y,
        w: COLORBAR_WIDTH,
        h: fit.h,
    };
    for y in 0..bar.h {
        let t = 1.0 - (f64::from(y) + 0.5) / f64::from(bar.h);
        let color = ramp_color(t);
        for x in 0..bar.w {
            image.set(bar.x + x, bar.y + y, color);
        }
    }
    draw_rect_outline(&mut image, bar, FRAME);
    let label_x = (bar.x + bar.w + 4) as i32;
    draw_text(
        &mut image,
        label_x,
        bar.y as i32,
        &legend.colorbar[2],
        TEXT,
        1,
    );
    if bar.h >= 24 {
        let mid_y = (bar.y + bar.h / 2) as i32 - 3;
        draw_text(&mut image, label_x, mid_y, &legend.colorbar[1], TEXT, 1);
    }
    let min_y = (bar.y + bar.h) as i32 - 7;
    draw_text(&mut image, label_x, min_y, &legend.colorbar[0], TEXT, 1);

    if titled {
        let title = options.title.trim().to_uppercase();
        draw_text(&mut image, fit.x as i32, 6, &title, TEXT, 2);
    }
    Ok(image)
}
#[cfg(test)]
mod tests {
    use super::{
        FigureOptions, HeatmapOptions, INFERNO, Sampling, ramp_color, render_heatmap,
        render_heatmap_figure,
    };
    use physis_discir::{Grid2D, Location, Scalar2D};

    fn linear_channel(byte: u8) -> f64 {
        let s = f64::from(byte) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }

    fn luminance(rgb: [u8; 3]) -> f64 {
        0.2126 * linear_channel(rgb[0])
            + 0.7152 * linear_channel(rgb[1])
            + 0.0722 * linear_channel(rgb[2])
    }

    #[test]
    fn inferno_lut_has_256_entries_and_canonical_endpoints() {
        assert_eq!(INFERNO.len(), 256);
        assert_eq!(INFERNO[0], [0, 0, 4]);
        assert_eq!(INFERNO[255], [252, 255, 164]);
        assert_eq!(ramp_color(0.0), [0, 0, 4, 255]);
        assert_eq!(ramp_color(1.0), [252, 255, 164, 255]);
        let middle = INFERNO[128];
        assert_eq!(ramp_color(0.5), [middle[0], middle[1], middle[2], 255]);
        assert_eq!(ramp_color(-1.0), ramp_color(0.0));
        assert_eq!(ramp_color(2.0), ramp_color(1.0));
        assert_eq!(ramp_color(f64::NAN), ramp_color(0.5));
    }

    #[test]
    fn inferno_luminance_is_strictly_monotone() {
        // Relative luminance from the sRGB bytes must rise for every step: the
        // table is perceptually ordered rather than a hue interpolation.
        let mut previous = -1.0;
        for (index, rgb) in INFERNO.iter().enumerate() {
            let value = luminance(*rgb);
            assert!(
                value > previous,
                "entry {index} luminance {value} is not above {previous}"
            );
            previous = value;
        }
        assert!(
            previous > 0.9,
            "top of the ramp should be light: {previous}"
        );
        assert!(luminance(INFERNO[0]) < 1.0e-3);
        assert!(INFERNO.windows(2).all(|pair| pair[0] != pair[1]));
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
        assert_eq!(image.pixel(0, 0), ramp_color(0.0));
        assert_eq!(image.pixel(1, 0), ramp_color(0.5));
        assert_eq!(image.pixel(2, 0), ramp_color(1.0));
    }

    #[test]
    fn downsampling_area_averages_and_nearest_is_opt_in() {
        // 4x1 ramp 0, 10, 10, 0 into 2 pixels: nearest would pick 0 then 10.
        let grid = Grid2D::new(0.0, 0.0, 4.0, 1.0, 4, 1).unwrap();
        let mut field = Scalar2D::cell(grid);
        for (i, value) in [0.0, 10.0, 10.0, 0.0].into_iter().enumerate() {
            field.set_value(i, 0, value);
        }
        let area = render_heatmap(&field, &HeatmapOptions::new(2, 1)).unwrap();
        assert_eq!(area.pixel(0, 0), ramp_color(0.5));
        assert_eq!(area.pixel(1, 0), ramp_color(0.5));
        let nearest = render_heatmap(
            &field,
            &HeatmapOptions::new(2, 1).with_sampling(Sampling::Nearest),
        )
        .unwrap();
        // Pixel-centre samples land on cells 1 and 3 -> values 10 and 0.
        assert_eq!(nearest.pixel(0, 0), ramp_color(1.0));
        assert_eq!(nearest.pixel(1, 0), ramp_color(0.0));
    }

    #[test]
    fn downsampling_handles_extreme_finite_ranges_and_skips_nan() {
        let grid = Grid2D::new(0.0, 0.0, 3.0, 1.0, 3, 1).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, -f64::MAX);
        field.set_value(1, 0, 0.0);
        field.set_value(2, 0, f64::MAX);
        let two = render_heatmap(&field, &HeatmapOptions::new(2, 1)).unwrap();
        // Footprints [0, 1.5) and [1.5, 3): both average to two-thirds of their extreme.
        assert_eq!(two.pixel(0, 0), ramp_color(1.0 / 6.0));
        assert_eq!(two.pixel(1, 0), ramp_color(5.0 / 6.0));
        let one = render_heatmap(&field, &HeatmapOptions::new(1, 1)).unwrap();
        assert_eq!(one.pixel(0, 0), ramp_color(0.5));

        let grid = Grid2D::new(0.0, 0.0, 3.0, 1.0, 3, 1).unwrap();
        let mut with_nan = Scalar2D::cell(grid);
        with_nan.set_value(0, 0, 0.0);
        with_nan.set_value(1, 0, f64::NAN);
        with_nan.set_value(2, 0, 10.0);
        let averaged = render_heatmap(&with_nan, &HeatmapOptions::new(1, 1)).unwrap();
        // NaN cells are skipped, so the finite mean is 5 -> t = 0.5.
        assert_eq!(averaged.pixel(0, 0), ramp_color(0.5));
    }

    #[test]
    fn nan_is_transparent_and_constant_fields_use_the_midpoint() {
        let grid = Grid2D::new(0.0, 0.0, 3.0, 1.0, 3, 1).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, 1.0);
        field.set_value(1, 0, f64::NAN);
        field.set_value(2, 0, 3.0);
        let image = render_heatmap(&field, &HeatmapOptions::new(3, 1)).unwrap();
        assert_eq!(image.pixel(0, 0)[3], 255);
        assert_eq!(image.pixel(1, 0), [0, 0, 0, 0]);
        assert_eq!(image.pixel(2, 0)[3], 255);

        let grid = Grid2D::square(1.0, 2).unwrap();
        let constant = Scalar2D::constant(grid, Location::Cell, 7.0);
        let image = render_heatmap(&constant, &HeatmapOptions::new(2, 2)).unwrap();
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(image.pixel(x, y), ramp_color(0.5));
        }
    }

    #[test]
    fn rows_are_flipped_so_y_points_up() {
        let grid = Grid2D::new(0.0, 0.0, 1.0, 2.0, 1, 2).unwrap();
        let mut field = Scalar2D::cell(grid);
        field.set_value(0, 0, 0.0);
        field.set_value(0, 1, 1.0);

        let image = render_heatmap(&field, &HeatmapOptions::new(1, 2)).unwrap();
        assert_eq!(image.pixel(0, 0), ramp_color(1.0));
        assert_eq!(image.pixel(0, 1), ramp_color(0.0));
    }

    #[test]
    fn fixed_range_clamps_outside_values() {
        let grid = Grid2D::square(1.0, 2).unwrap();
        let field = Scalar2D::from_fn(grid, Location::Cell, |x, _| x);
        let image =
            render_heatmap(&field, &HeatmapOptions::new(2, 2).with_range(0.0, 10.0)).unwrap();
        // Cell centres x = 0.25 and 0.75 map to t = 0.025 and 0.075.
        assert_eq!(image.pixel(0, 0), ramp_color(0.025));
        assert_eq!(image.pixel(1, 1), ramp_color(0.075));
    }

    #[test]
    fn zero_size_is_rejected() {
        let field = Scalar2D::cell(Grid2D::square(1.0, 2).unwrap());
        assert!(render_heatmap(&field, &HeatmapOptions::new(0, 4)).is_err());
        assert!(render_heatmap_figure(&field, &FigureOptions::new("f").with_size(0, 4)).is_err());
    }

    fn lut_colour(pixel: [u8; 4]) -> bool {
        pixel[3] == 255 && INFERNO.contains(&[pixel[0], pixel[1], pixel[2]])
    }

    #[test]
    fn figure_fits_physical_aspect_and_draws_colourbar() {
        // A 2:1 physical domain sampled by 32x16 square cells.
        let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 32, 16).unwrap();
        let field = Scalar2D::from_fn(grid, Location::Cell, |x, y| x + y);
        let image = render_heatmap_figure(
            &field,
            &FigureOptions::new("temperature").with_size(400, 200),
        )
        .unwrap();
        assert_eq!((image.width(), image.height()), (400, 200));
        // Group columns that contain heatmap colours: the plot is a wide run
        // and the colourbar a separate 12-pixel run to its right.
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for x in 0..image.width() {
            let has_colour = (0..image.height()).any(|y| lut_colour(image.pixel(x, y)));
            if !has_colour {
                continue;
            }
            match runs.last_mut() {
                Some((_, end)) if *end + 1 == x => *end = x,
                _ => runs.push((x, x)),
            }
        }
        let wide: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a > 20).collect();
        let narrow: Vec<(u32, u32)> = runs.iter().copied().filter(|(a, b)| b - a <= 20).collect();
        assert_eq!(wide.len(), 1, "expected one plot run, got {runs:?}");
        let (plot_x0, plot_x1) = wide[0];
        let mut plot_y0 = u32::MAX;
        let mut plot_y1 = 0u32;
        for y in 0..image.height() {
            for x in plot_x0..=plot_x1 {
                if lut_colour(image.pixel(x, y)) {
                    plot_y0 = plot_y0.min(y);
                    plot_y1 = plot_y1.max(y);
                }
            }
        }
        let plot_aspect = (plot_x1 - plot_x0 + 1) as f64 / (plot_y1 - plot_y0 + 1) as f64;
        assert!(
            (plot_aspect - 2.0).abs() < 0.08,
            "plot aspect {plot_aspect} should be 2:1"
        );
        // The 1-pixel frame on each side is not a LUT colour, so the visible
        // gradient run is two pixels narrower than the bar rectangle.
        assert!(
            narrow
                .iter()
                .any(|(a, b)| b - a + 3 == super::COLORBAR_WIDTH),
            "expected a {}-pixel colourbar (two frame pixels), got {runs:?}",
            super::COLORBAR_WIDTH
        );
        // Labels/frame/title are opaque non-LUT pixels outside the heatmap.
        let legend_pixels = (0..image.height())
            .flat_map(|y| (0..image.width()).map(move |x| (x, y)))
            .filter(|(x, y)| {
                let pixel = image.pixel(*x, *y);
                pixel[3] == 255 && !lut_colour(pixel)
            })
            .count();
        assert!(legend_pixels > 50, "legend pixels: {legend_pixels}");
    }

    #[test]
    fn small_figure_falls_back_to_plain_aspect_fitted_heatmap() {
        let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 16, 8).unwrap();
        let field = Scalar2D::from_fn(grid, Location::Cell, |x, y| x + y);
        let image =
            render_heatmap_figure(&field, &FigureOptions::new("temperature").with_size(64, 48))
                .unwrap();
        assert_eq!((image.width(), image.height()), (64, 48));
        // 2:1 field fitted into 64x48 is 64x32, centred vertically at y=8.
        for x in 0..64 {
            assert_eq!(image.pixel(x, 0)[3], 0);
            assert_eq!(image.pixel(x, 47)[3], 0);
            assert_eq!(image.pixel(x, 8)[3], 255);
            assert_eq!(image.pixel(x, 39)[3], 255);
        }
    }
}
