//! Command-line field export through `physis-io`.
//!
//! The run produces its final scalar field in [`crate::simulate::FinalField`];
//! this module writes the requested `.vti`, PNG heatmap and `.pvd` series and
//! reports the bytes each file occupies.

use std::fs;
use std::path::{Path, PathBuf};

use physis_io::heatmap::{FigureOptions, render_heatmap_figure};
use physis_io::{SeriesWriter, VtiImage, encode_png};

use crate::simulate::{FinalField, FrameSink};

/// Paths and options selected on the command line for field export.
#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    /// Final field written as a VTK XML image.
    pub vti: Option<PathBuf>,
    /// Final 2D field written as a PNG heatmap.
    pub png: Option<PathBuf>,
    /// Outer canvas size of the annotated PNG heatmap, e.g. `512x512`. The
    /// field is fitted at its physical aspect ratio inside this canvas (with
    /// transparent padding and a colourbar/axes legend), never stretched.
    /// `None` picks a 512-pixel plot plus legend margins.
    pub png_size: Option<(u32, u32)>,
    /// Directory for a `.vti` frame series and its `.pvd` index.
    pub pvd: Option<PathBuf>,
    /// Write a PVD frame every N steps; `None` writes only the final frame.
    pub pvd_every: Option<usize>,
}

impl ExportOptions {
    /// Whether any export was requested.
    pub fn requested(&self) -> bool {
        self.vti.is_some() || self.png.is_some() || self.pvd.is_some()
    }
}

/// Writes the requested artifacts and records their paths and sizes.
pub struct Exporter {
    options: ExportOptions,
    series: Option<SeriesState>,
    written: Vec<(PathBuf, u64)>,
}

struct SeriesState {
    writer: SeriesWriter,
    dir: PathBuf,
    reserved: Vec<PathBuf>,
    next_frame: usize,
    last_time: Option<f64>,
}

// Resolve existing symlinks and relative aliases even when the output file
// itself does not yet exist.
fn resolve(path: &Path) -> Result<PathBuf, String> {
    let absolute = std::path::absolute(path)
        .map_err(|error| format!("could not resolve {}: {error}", path.display()))?;
    for ancestor in absolute.ancestors() {
        if let Ok(mut resolved) = fs::canonicalize(ancestor) {
            // Handle paths like new-directory/../source.phys before any
            // directories are created. Resolve existing symlinks first.
            for component in absolute.strip_prefix(ancestor).unwrap().components() {
                if component == std::path::Component::ParentDir {
                    resolved.pop();
                } else {
                    resolved.push(component);
                }
            }
            return Ok(resolved);
        }
    }
    Err(format!("could not resolve {}", path.display()))
}

fn conflicts(path: &Path, other: &Path) -> bool {
    if path.starts_with(other) || other.starts_with(path) {
        return true;
    }
    // Canonicalisation leaves hard links under their different names.
    #[cfg(unix)]
    if let (Ok(a), Ok(b)) = (fs::metadata(path), fs::metadata(other)) {
        use std::os::unix::fs::MetadataExt;
        return a.dev() == b.dev() && a.ino() == b.ino();
    }
    false
}

fn distinct_path(path: &Path, reserved: &[PathBuf]) -> Result<PathBuf, String> {
    let resolved = resolve(path)?;
    if reserved.iter().any(|other| conflicts(&resolved, other)) {
        return Err(format!(
            "export path {} conflicts with the input or another output",
            path.display()
        ));
    }
    Ok(resolved)
}

fn frame_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("frame-{index:04}.vti"))
}

impl Exporter {
    /// Prepares the exporter, creating the PVD directory and collection.
    ///
    /// # Errors
    ///
    /// Returns a message for conflicting paths or when the series cannot be created.
    pub fn new(source: &Path, options: ExportOptions) -> Result<Self, String> {
        let mut reserved = vec![resolve(source)?];
        for path in options.vti.iter().chain(&options.png) {
            reserved.push(distinct_path(path, &reserved)?);
        }
        let series = match &options.pvd {
            Some(dir) => {
                // Validate before replacing any existing collection.
                reserved.push(distinct_path(&dir.join("series.pvd"), &reserved)?);
                distinct_path(&frame_path(dir, 0), &reserved)?;
                let writer = SeriesWriter::create(dir, "series.pvd").map_err(|error| {
                    format!(
                        "could not create the PVD series in {}: {error}",
                        dir.display()
                    )
                })?;
                Some(SeriesState {
                    writer,
                    dir: dir.clone(),
                    reserved,
                    next_frame: 0,
                    last_time: None,
                })
            }
            None => None,
        };
        Ok(Self {
            options,
            series,
            written: Vec::new(),
        })
    }

    /// Writes the requested final artifacts and returns the files written.
    ///
    /// # Errors
    ///
    /// Returns a message when a file cannot be encoded or written.
    pub fn finish(
        &mut self,
        field: Option<&FinalField>,
        time: f64,
    ) -> Result<&[(PathBuf, u64)], String> {
        if let Some(field) = field {
            if self.series.is_some() {
                self.add_frame(field, time)?;
            }
            if let Some(path) = self.options.vti.clone() {
                let bytes = encode_vti(field);
                self.write(&path, &bytes)?;
            }
            if let Some(path) = self.options.png.clone() {
                let bytes = encode_heatmap(field, self.options.png_size)?;
                self.write(&path, &bytes)?;
            }
        }
        if let Some(series) = &self.series {
            let collection = series.writer.collection_path().to_path_buf();
            let size = fs::metadata(&collection)
                .map_err(|error| format!("could not stat {}: {error}", collection.display()))?
                .len();
            self.written.push((collection, size));
        }
        Ok(&self.written)
    }

    fn add_frame(&mut self, field: &FinalField, time: f64) -> Result<(), String> {
        let series = self
            .series
            .as_mut()
            .ok_or_else(|| "no PVD series was configured".to_owned())?;
        if series
            .last_time
            .is_some_and(|last| last.to_bits() == time.to_bits())
        {
            return Ok(());
        }
        let path = frame_path(&series.dir, series.next_frame);
        if series.next_frame > 0 {
            distinct_path(&path, &series.reserved)?;
        }
        let bytes = encode_vti(field);
        fs::write(&path, &bytes)
            .map_err(|error| format!("could not write {}: {error}", path.display()))?;
        series.writer.add_frame(time, &path).map_err(|error| {
            format!(
                "could not index {} in the PVD collection: {error}",
                path.display()
            )
        })?;
        series.next_frame += 1;
        series.last_time = Some(time);
        self.written.push((path, bytes.len() as u64));
        Ok(())
    }

    fn write(&mut self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "could not create the directory {}: {error}",
                    parent.display()
                )
            })?;
        }
        fs::write(path, bytes)
            .map_err(|error| format!("could not write {}: {error}", path.display()))?;
        self.written.push((path.to_path_buf(), bytes.len() as u64));
        Ok(())
    }
}

impl FrameSink for Exporter {
    fn due(&self, step: usize) -> bool {
        self.series.is_some()
            && self
                .options
                .pvd_every
                .is_some_and(|every| every > 0 && step.is_multiple_of(every))
    }

    fn record(&mut self, step: usize, time: f64, field: &FinalField) -> Result<(), String> {
        if self.due(step) {
            self.add_frame(field, time)?;
        }
        Ok(())
    }
}

fn encode_vti(field: &FinalField) -> Vec<u8> {
    match field {
        FinalField::TwoD { name, field } => VtiImage::from_scalar(field, name.clone()).to_bytes(),
        FinalField::ThreeD { name, field } => {
            VtiImage::from_scalar3d(field, name.clone()).to_bytes()
        }
    }
}

fn encode_heatmap(field: &FinalField, size: Option<(u32, u32)>) -> Result<Vec<u8>, String> {
    let FinalField::TwoD { name, field } = field else {
        return Err("a PNG heatmap needs a 2D field".to_owned());
    };
    // The figure renderer keeps the grid's physical aspect ratio (`dx * nx` by
    // `dy * ny`), area-averages when the canvas is below grid resolution,
    // prints coordinate axes and the field name, and draws an inferno
    // colourbar labelled with the colour-range endpoints. Canvases too small
    // for labels fall back to a plain aspect-fitted heatmap.
    let mut options = FigureOptions::new(name);
    if let Some((width, height)) = size {
        options = options.with_size(width, height);
    }
    let image = render_heatmap_figure(field, &options)
        .map_err(|error| format!("could not render the heatmap: {error}"))?;
    Ok(encode_png(&image))
}
