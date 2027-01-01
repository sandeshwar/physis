//! Files of building blocks and their imports.

use std::fs;
use std::path::{Path, PathBuf};

use physis_syntax::ast::blocks::{Block, Import, Object, Scene};
use physis_syntax::{Item, Span};

use super::Problem;
use super::value::{Fault, fault};

#[derive(Clone, Debug)]
pub(super) struct File {
    path: PathBuf,
    source: String,
    /// Numbers of the imported files.
    pub imports: Vec<usize>,
    pub objects: Vec<Object>,
    pub scenes: Vec<Scene>,
}

impl File {
    fn new(path: &Path, source: &str) -> Self {
        Self {
            path: path.to_path_buf(),
            source: source.to_string(),
            imports: Vec::new(),
            objects: Vec::new(),
            scenes: Vec::new(),
        }
    }

    pub fn problem(&self, declaration: Option<&str>, fault: Fault) -> Problem {
        let start = fault.span.start.min(self.source.len());
        let before = self.source.get(..start).unwrap_or(&self.source);
        let line = before.rfind('\n').map_or(before, |end| &before[end + 1..]);
        Problem {
            path: self.path.clone(),
            line: before.matches('\n').count() + 1,
            column: line.chars().count() + 1,
            declaration: declaration.map(str::to_string),
            message: fault.message,
        }
    }

    /// Where something in this file is, for a message about another place.
    pub fn place(&self, span: Span) -> String {
        let problem = self.problem(None, fault(span, ""));
        format!(
            "{}:{}:{}",
            self.path.display(),
            problem.line,
            problem.column
        )
    }

    /// Keep the objects and scenes, and return the imports.
    fn read(&mut self) -> Result<Vec<Import>, Vec<Problem>> {
        let items = physis_syntax::parse(&self.source).map_err(|errors| {
            let problems = errors.into_iter();
            problems
                .map(|error| self.problem(None, fault(error.span, error.message)))
                .collect::<Vec<Problem>>()
        })?;
        let mut imports = Vec::new();
        for item in items {
            match item {
                Item::Block(Block::Import(import)) => imports.push(import),
                Item::Block(Block::Object(object)) => self.objects.push(object),
                Item::Block(Block::Scene(scene)) => self.scenes.push(scene),
                other => {
                    let message =
                        "a file of building blocks holds only `import`, `object` and `scene`";
                    return Err(vec![self.problem(None, fault(other.span(), message))]);
                }
            }
        }
        Ok(imports)
    }
}

/// Read a file and all that it needs. The file itself comes first.
pub(super) fn load(path: &Path, source: &str) -> Result<Vec<File>, Vec<Problem>> {
    // The same file can be written in several ways.
    let key = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut files = vec![File::new(path, source)];
    let mut keys = vec![key(path)];
    let mut problems = Vec::new();
    let mut index = 0;
    while index < files.len() {
        let imports = match files[index].read() {
            Ok(imports) => imports,
            Err(found) => {
                problems.extend(found);
                Vec::new()
            }
        };
        for import in imports {
            let folder = files[index].path.parent().unwrap_or(Path::new(""));
            let path = folder.join(&import.path);
            let known = keys.iter().position(|known| *known == key(&path));
            let number = match known {
                Some(number) => number,
                None => match fs::read_to_string(&path) {
                    Ok(source) => {
                        keys.push(key(&path));
                        files.push(File::new(&path, &source));
                        files.len() - 1
                    }
                    Err(error) => {
                        let message = format!("cannot read {}: {error}", path.display());
                        problems.push(files[index].problem(None, fault(import.span, message)));
                        continue;
                    }
                },
            };
            if number != index && !files[index].imports.contains(&number) {
                files[index].imports.push(number);
            }
        }
        index += 1;
    }
    problems.extend(files.iter().flat_map(|file| clashes(file, &files)));
    if problems.is_empty() {
        Ok(files)
    } else {
        Err(problems)
    }
}

/// Names that would mean two things in a file.
fn clashes(file: &File, files: &[File]) -> Vec<Problem> {
    let mut seen: Vec<(&str, &File)> = Vec::new();
    let mut problems = Vec::new();
    let imported = file.imports.iter().map(|&number| &files[number]);
    for source in imported.chain([file]) {
        for object in &source.objects {
            let first = seen.iter().find(|(name, _)| *name == object.name);
            if let Some((_, first)) = first {
                let own = std::ptr::eq(source, file);
                let span = if own { object.span } else { Span::new(0, 0) };
                let message = format!(
                    "there are two objects `{}`, in {} and {}",
                    object.name,
                    first.path.display(),
                    source.path.display()
                );
                problems.push(file.problem(None, fault(span, message)));
            }
            seen.push((&object.name, source));
        }
    }
    for (index, scene) in file.scenes.iter().enumerate() {
        if file.scenes[..index].iter().any(|s| s.name == scene.name) {
            let message = format!("there already is a scene `{}`", scene.name);
            problems.push(file.problem(None, fault(scene.span, message)));
        }
    }
    problems
}
