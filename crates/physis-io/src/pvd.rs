//! ParaView collection (`.pvd`) files for time series.
//!
//! A `.pvd` file is a small XML index over per-frame `.vti` files:
//!
//! ```text
//! <?xml version="1.0"?>
//! <VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
//!   <Collection>
//!     <DataSet timestep="0" group="" part="0" file="frame-0000.vti"/>
//!   </Collection>
//! </VTKFile>
//! ```
//!
//! The collection only *names* frames. Writing the frame files is the
//! caller's job — this module never invents a naming scheme or touches the
//! `.vti` payload — so a run can index frames it already wrote.
//!
//! [`SeriesWriter`] is the incremental form: [`SeriesWriter::add_frame`]
//! records a frame and rewrites the `.pvd` immediately, so a long run leaves a
//! valid collection behind at every step. Times are matched by their exact
//! bit pattern, so adding the same timestamp twice is an error rather than a
//! silently overwritten frame.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// One frame of a collection: a time and a path to a `.vti` file.
#[derive(Clone, Debug, PartialEq)]
pub struct PvdFrame {
    /// Simulation time of the frame, in seconds.
    pub time: f64,
    /// Path of the frame file, as written into the `.pvd`.
    pub file: String,
}

/// An ordered collection of frames, ready to be written as a `.pvd`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pvd {
    frames: Vec<PvdFrame>,
}

impl Pvd {
    /// An empty collection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a frame.
    ///
    /// # Errors
    ///
    /// Returns [`PvdError::DuplicateTime`] when `time` is already present and
    /// [`PvdError::NonFiniteTime`] when it is NaN or infinite.
    pub fn push(&mut self, time: f64, file: impl Into<String>) -> Result<(), PvdError> {
        check_time(time)?;
        if self
            .frames
            .iter()
            .any(|frame| frame.time.to_bits() == time.to_bits())
        {
            return Err(PvdError::DuplicateTime(time));
        }
        self.frames.push(PvdFrame {
            time,
            file: file.into(),
        });
        Ok(())
    }

    /// The frames in insertion order.
    pub fn frames(&self) -> &[PvdFrame] {
        &self.frames
    }

    /// The `.pvd` XML text.
    pub fn to_xml(&self) -> String {
        let mut out = String::from("<?xml version=\"1.0\"?>\n");
        out.push_str("<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
        out.push_str("  <Collection>\n");
        for frame in &self.frames {
            out.push_str(&format!(
                "    <DataSet timestep=\"{}\" group=\"\" part=\"0\" file=\"{}\"/>\n",
                frame.time,
                xml_escape(&frame.file)
            ));
        }
        out.push_str("  </Collection>\n");
        out.push_str("</VTKFile>\n");
        out
    }

    /// Writes the collection to `path`.
    ///
    /// # Errors
    ///
    /// Propagates the filesystem error.
    pub fn write(&self, path: impl AsRef<Path>) -> io::Result<()> {
        fs::write(path, self.to_xml())
    }

    /// Parses a `.pvd` written by [`Pvd::to_xml`].
    ///
    /// # Errors
    ///
    /// Returns [`PvdError::Malformed`] for a file that is not a VTK collection
    /// or whose `DataSet` entries lack `timestep`/`file`, and
    /// [`PvdError::DuplicateTime`] if two entries share a timestamp.
    pub fn parse(xml: &str) -> Result<Self, PvdError> {
        if !xml.contains(r#"type="Collection""#) {
            return Err(PvdError::Malformed("not a VTK collection".into()));
        }
        let (_, body) = xml
            .split_once("<Collection>")
            .ok_or_else(|| PvdError::Malformed("missing <Collection>".into()))?;
        let body = body
            .trim_end()
            .strip_suffix("</VTKFile>")
            .and_then(|text| text.trim_end().strip_suffix("</Collection>"))
            .ok_or_else(|| PvdError::Malformed("unterminated collection".into()))?;
        let mut pvd = Self::new();
        for chunk in body.split("<DataSet").skip(1) {
            let (tag, _) = chunk
                .split_once("/>")
                .ok_or_else(|| PvdError::Malformed("unterminated <DataSet>".into()))?;
            let time = attr(tag, "timestep")?
                .parse::<f64>()
                .map_err(|_| PvdError::Malformed("bad timestep".into()))?;
            let file = unescape(attr(tag, "file")?);
            pvd.push(time, file)?;
        }
        Ok(pvd)
    }

    /// Reads and parses a `.pvd` file.
    ///
    /// # Errors
    ///
    /// Propagates filesystem errors and reports malformed files through
    /// [`PvdError`].
    pub fn read(path: impl AsRef<Path>) -> Result<Self, PvdError> {
        let text = fs::read_to_string(path)?;
        Self::parse(&text)
    }
}

/// Appends frames to a `.pvd` while a run progresses.
///
/// The collection is rewritten on every [`SeriesWriter::add_frame`], so the
/// index is always valid for the frames added so far — a crashed run still
/// leaves a collection ParaView can open.
#[derive(Clone, Debug)]
pub struct SeriesWriter {
    dir: PathBuf,
    collection: PathBuf,
    collection_dir: PathBuf,
    pvd: Pvd,
}

impl SeriesWriter {
    /// Starts a series in `dir`, indexed by `collection` (a `.pvd` name or
    /// relative path). The directory and an empty collection are created.
    ///
    /// # Errors
    ///
    /// Propagates filesystem errors from creating the directory or the initial
    /// collection file.
    pub fn create(dir: impl AsRef<Path>, collection: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let collection = dir.join(collection.as_ref());
        let parent = collection.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "collection needs a file name")
        })?;
        fs::create_dir_all(parent)?;
        let dir = normalize_path(&std::path::absolute(dir)?);
        let collection_dir = normalize_path(&std::path::absolute(parent)?);
        let writer = Self {
            dir,
            collection,
            collection_dir,
            pvd: Pvd::new(),
        };
        writer.write()?;
        Ok(writer)
    }

    /// Records a frame and rewrites the collection.
    ///
    /// `file` may be absolute, relative to the working directory, or relative
    /// to the series directory; when it lives under the series directory the
    /// stored path is relative, so the collection stays movable.
    ///
    /// # Errors
    ///
    /// [`PvdError::DuplicateTime`] when the time was already recorded,
    /// [`PvdError::NonFiniteTime`] for NaN/infinite times, and
    /// [`PvdError::Io`] when the collection cannot be rewritten (the frame is
    /// then not recorded).
    pub fn add_frame(&mut self, time: f64, file: impl AsRef<Path>) -> Result<(), PvdError> {
        check_time(time)?;
        let file = file.as_ref();
        let target = if file.is_absolute() {
            normalize_path(file)
        } else {
            let from_cwd = normalize_path(&std::path::absolute(file)?);
            if from_cwd.starts_with(&self.dir) || file.exists() {
                from_cwd
            } else {
                normalize_path(&self.dir.join(file))
            }
        };
        let stored = match relative_path(&self.collection_dir, &target) {
            Some(rel) => slash_path(&rel),
            None => slash_path(&target),
        };
        self.pvd.push(time, stored)?;
        if let Err(error) = self.write() {
            self.pvd.frames.pop();
            return Err(PvdError::Io(error));
        }
        Ok(())
    }

    /// The frames recorded so far.
    pub fn frames(&self) -> &[PvdFrame] {
        self.pvd.frames()
    }

    /// Path of the `.pvd` file.
    pub fn collection_path(&self) -> &Path {
        &self.collection
    }

    /// Rewrites the collection from the recorded frames.
    ///
    /// # Errors
    ///
    /// Propagates the filesystem error.
    pub fn write(&self) -> io::Result<()> {
        // Keep the previous index readable until its replacement is complete.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let (temp, mut file) = loop {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let temp = self
                .collection
                .with_extension(format!("pvd.{}.{sequence}.tmp", std::process::id()));
            match fs::File::create_new(&temp) {
                Ok(file) => break (temp, file),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        };
        let result = file.write_all(self.pvd.to_xml().as_bytes());
        drop(file);
        let result = result.and_then(|()| fs::rename(&temp, &self.collection));
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
}

/// Why a collection could not be built or read.
#[derive(Debug)]
pub enum PvdError {
    /// Two frames share the same timestamp.
    DuplicateTime(f64),
    /// The timestamp is NaN or infinite.
    NonFiniteTime(f64),
    /// The bytes are not a `.pvd` this reader understands.
    Malformed(String),
    /// A filesystem operation failed.
    Io(io::Error),
}

impl std::fmt::Display for PvdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PvdError::DuplicateTime(time) => write!(f, "duplicate frame time {time}"),
            PvdError::NonFiniteTime(time) => write!(f, "non-finite frame time {time}"),
            PvdError::Malformed(message) => write!(f, "malformed .pvd: {message}"),
            PvdError::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PvdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PvdError::DuplicateTime(_) | PvdError::NonFiniteTime(_) | PvdError::Malformed(_) => {
                None
            }
            PvdError::Io(error) => Some(error),
        }
    }
}

impl From<io::Error> for PvdError {
    fn from(error: io::Error) -> Self {
        PvdError::Io(error)
    }
}

fn check_time(time: f64) -> Result<(), PvdError> {
    if time.is_finite() {
        Ok(())
    } else {
        Err(PvdError::NonFiniteTime(time))
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !matches!(out.components().next_back(), Some(Component::RootDir)) {
                    out.push(component);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn relative_path(from: &Path, to: &Path) -> Option<PathBuf> {
    use std::path::Component;
    let from_parts: Vec<Component<'_>> = from.components().collect();
    let to_parts: Vec<Component<'_>> = to.components().collect();
    if from_parts.first() != to_parts.first() {
        return None;
    }
    let common = from_parts
        .iter()
        .zip(to_parts.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let mut rel = PathBuf::new();
    for part in &from_parts[common..] {
        if matches!(part, Component::Normal(_)) {
            rel.push("..");
        }
    }
    for part in &to_parts[common..] {
        rel.push(part.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        rel.push(".");
    }
    Some(rel)
}

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn attr<'a>(text: &'a str, key: &str) -> Result<&'a str, PvdError> {
    let mut from = 0;
    while let Some(offset) = text[from..].find(key) {
        let start = from + offset;
        let bounded = start == 0 || text.as_bytes()[start - 1].is_ascii_whitespace();
        let after = &text[start + key.len()..];
        if !bounded {
            from = start + key.len();
            continue;
        }
        if let Some(rest) = after.strip_prefix("=\"") {
            let end = rest
                .find('"')
                .ok_or_else(|| PvdError::Malformed(format!("unterminated {key}")))?;
            return Ok(&rest[..end]);
        }
        from = start + key.len();
    }
    Err(PvdError::Malformed(format!("missing {key}")))
}

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            other => out.push(other),
        }
    }
    out
}

fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::{Pvd, PvdError, SeriesWriter};
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("physis-pvd-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn collection_round_trips_frame_times_in_order() {
        let mut pvd = Pvd::new();
        pvd.push(0.0, "frame-0000.vti").unwrap();
        pvd.push(0.5, "frame-0001.vti").unwrap();
        pvd.push(1.25, "frame-0002.vti").unwrap();

        let xml = pvd.to_xml();
        assert!(xml.starts_with(r#"<?xml version="1.0"?>"#));
        assert!(xml.contains(r#"<VTKFile type="Collection""#));
        assert!(xml.contains(r#"timestep="0""#));
        assert!(xml.contains(r#"file="frame-0001.vti""#));

        let back = Pvd::parse(&xml).unwrap();
        assert_eq!(back, pvd);
        let times: Vec<f64> = back.frames().iter().map(|frame| frame.time).collect();
        assert_eq!(times, [0.0, 0.5, 1.25]);
    }

    #[test]
    fn signed_zeros_remain_distinct_and_truncated_xml_is_rejected() {
        let mut pvd = Pvd::new();
        pvd.push(-0.0, "a.vti").unwrap();
        pvd.push(0.0, "b.vti").unwrap();
        let xml = pvd.to_xml();
        let back = Pvd::parse(&xml).unwrap();
        assert!(back.frames()[0].time.is_sign_negative());
        assert!(back.frames()[1].time.is_sign_positive());
        assert!(matches!(
            Pvd::parse(xml.split_once("/>").unwrap().0),
            Err(PvdError::Malformed(_))
        ));
    }

    #[test]
    fn nested_collection_resolves_frames_from_its_own_directory() {
        let dir = temp_dir("nested");
        let mut series = SeriesWriter::create(&dir, "indexes/series.pvd").unwrap();
        series.add_frame(0.0, dir.join("initial.vti")).unwrap();
        series.add_frame(1.0, "final.vti").unwrap();
        let parsed = Pvd::read(series.collection_path()).unwrap();
        assert_eq!(parsed.frames()[0].file, "../initial.vti");
        assert_eq!(parsed.frames()[1].file, "../final.vti");

        // Force the final rename to fail and check that add_frame rolls back.
        fs::rename(series.collection_path(), dir.join("saved.pvd")).unwrap();
        fs::create_dir(series.collection_path()).unwrap();
        assert!(matches!(
            series.add_frame(2.0, "later.vti"),
            Err(PvdError::Io(_))
        ));
        assert_eq!(series.frames(), parsed.frames());
        assert_eq!(fs::read_dir(dir.join("indexes")).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn duplicate_timestamp_is_a_typed_error() {
        let mut pvd = Pvd::new();
        pvd.push(0.25, "a.vti").unwrap();
        assert!(matches!(
            pvd.push(0.25, "b.vti"),
            Err(PvdError::DuplicateTime(time)) if time == 0.25
        ));
        assert_eq!(pvd.frames().len(), 1);
    }

    #[test]
    fn series_writer_indexes_frames_relative_to_the_directory() {
        let dir = temp_dir("series");
        let mut series = SeriesWriter::create(&dir, "series.pvd").unwrap();

        for (step, time) in [0.0, 0.1, 0.2].iter().enumerate() {
            let frame = dir.join(format!("frame-{step:04}.vti"));
            fs::write(&frame, b"placeholder").unwrap();
            series.add_frame(*time, &frame).unwrap();
            assert!(matches!(
                series.add_frame(*time, &frame),
                Err(PvdError::DuplicateTime(_))
            ));
        }
        assert_eq!(series.frames().len(), 3);

        let parsed = Pvd::read(series.collection_path()).unwrap();
        assert_eq!(parsed, series.pvd);
        assert_eq!(parsed.frames()[2].file, "frame-0002.vti");
        let times: Vec<f64> = parsed.frames().iter().map(|frame| frame.time).collect();
        assert_eq!(times, [0.0, 0.1, 0.2]);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn non_finite_time_is_rejected() {
        let mut pvd = Pvd::new();
        assert!(matches!(
            pvd.push(f64::NAN, "a.vti"),
            Err(PvdError::NonFiniteTime(_))
        ));
    }

    #[test]
    fn attr_requires_whitespace_word_boundary() {
        let xml = r#"<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
    <DataSet mytimestep="99" timestep="0.5" group="" part="0" profile="wrong.vti" file="right.vti"/>
  </Collection>
</VTKFile>
"#;
        let parsed = Pvd::parse(xml).unwrap();
        assert_eq!(parsed.frames().len(), 1);
        assert_eq!(parsed.frames()[0].time, 0.5);
        assert_eq!(parsed.frames()[0].file, "right.vti");

        let missing = r#"<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
    <DataSet mytimestep="99" file="right.vti"/>
  </Collection>
</VTKFile>
"#;
        assert!(matches!(Pvd::parse(missing), Err(PvdError::Malformed(_))));
    }

    #[test]
    fn series_writer_normalizes_parent_dirs_and_external_paths() {
        let root = temp_dir("paths");
        let dir = root.join("series");
        let sibling = root.join("outside");
        fs::create_dir_all(&sibling).unwrap();
        let outside_frame = sibling.join("frame.vti");
        fs::write(&outside_frame, b"placeholder").unwrap();

        let mut series = SeriesWriter::create(&dir, "indexes/series.pvd").unwrap();
        series.add_frame(0.0, dir.join("sub/../local.vti")).unwrap();
        series.add_frame(1.0, "sub/../rel.vti").unwrap();
        series
            .add_frame(2.0, dir.join("../outside/frame.vti"))
            .unwrap();

        let parsed = Pvd::read(series.collection_path()).unwrap();
        assert_eq!(parsed.frames()[0].file, "../local.vti");
        assert_eq!(parsed.frames()[1].file, "../rel.vti");
        assert_eq!(parsed.frames()[2].file, "../../outside/frame.vti");
        let resolved = super::normalize_path(
            &series
                .collection_path()
                .parent()
                .unwrap()
                .join(&parsed.frames()[2].file),
        );
        assert_eq!(resolved, super::normalize_path(&outside_frame));

        let rel = super::relative_path(
            &PathBuf::from("/a/b/indexes"),
            &PathBuf::from("/a/other/out.vti"),
        )
        .unwrap();
        assert_eq!(super::slash_path(&rel), "../../other/out.vti");
        fs::remove_dir_all(&root).unwrap();
    }
}
