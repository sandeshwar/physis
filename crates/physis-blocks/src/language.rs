//! Building blocks from `.phys` files.
//!
//! A [`Module`] is a file with `import`, `object` and `scene` declarations,
//! together with the files that it imports. It builds the same
//! [`Object`] and [`Scene`] that Rust code would
//! build, so it adds no physics of its own.
//!
//! ```
//! use physis_blocks::Library;
//! use physis_blocks::language::Module;
//!
//! let source = "
//! object Ball(radius: 5<cm>) {
//!     piece ball { shape: sphere(radius), material: structural_steel }
//! }
//! scene Drop for 0.4<s> {
//!     floor: structural_steel
//!     temperature: 293.15<K>
//!     place ball = Ball() { stands_at: (0, 0, 50)<cm> }
//! }";
//! let module = Module::new("ball.phys".as_ref(), source, Library::builtin()?).unwrap();
//! let mut run = module.scene("Drop").unwrap();
//! run.scene.advance(run.duration)?;
//! assert_eq!(run.scene.hits().len(), 1);
//! # Ok::<(), physis_blocks::BlockError>(())
//! ```

mod files;
mod objects;
mod scenes;
mod value;

use std::fmt;
use std::path::{Path, PathBuf};

use crate::{ASSUMABLE, BlockError, Library, Object, PairProperty, Scene};
use physis_materials::MaterialError;
use physis_materials::materials::canonical_unit_for;
use physis_syntax::ast::blocks as ast;

use files::File;
use value::Fault;

/// Something wrong at a place in a file.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub path: PathBuf,
    /// Line and column, both counted from 1.
    pub line: usize,
    pub column: usize,
    /// The object or scene it is in.
    pub declaration: Option<String>,
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: error: ",
            self.path.display(),
            self.line,
            self.column
        )?;
        if let Some(name) = &self.declaration {
            write!(f, "{name}: ")?;
        }
        write!(f, "{}", self.message)
    }
}

/// A file of building blocks with its imports.
#[derive(Clone, Debug)]
pub struct Module {
    /// The file itself comes first.
    files: Vec<File>,
    library: Library,
}

/// A scene that is ready to start.
#[derive(Clone, Debug)]
pub struct Run {
    pub scene: Scene,
    /// How long it should run, in s.
    pub duration: f64,
}

impl Module {
    /// Read the declarations of a file, and the files that it imports. Their
    /// paths are relative to the file.
    ///
    /// # Errors
    ///
    /// Returns every syntax problem, import that cannot be read, and name that
    /// is used twice.
    pub fn new(path: &Path, source: &str, library: Library) -> Result<Self, Vec<Problem>> {
        let files = files::load(path, source)?;
        Ok(Self { files, library })
    }

    /// Names of the objects in the file, without imported ones.
    pub fn objects(&self) -> impl Iterator<Item = &str> {
        self.files[0].objects.iter().map(|object| &*object.name)
    }

    /// Names of the scenes in the file.
    pub fn scenes(&self) -> impl Iterator<Item = &str> {
        self.files[0].scenes.iter().map(|scene| &*scene.name)
    }

    /// Build an object with its default parameters.
    ///
    /// # Errors
    ///
    /// Returns the first problem in it.
    ///
    /// # Panics
    ///
    /// Panics if [`Module::objects`] does not list the name.
    pub fn object(&self, name: &str) -> Result<Object, Problem> {
        let found = self.files[0].objects.iter().find(|item| item.name == name);
        let Some(declared) = found else {
            panic!("there is no object {name}");
        };
        objects::Builder::new(self).default(0, declared)
    }

    /// Set a scene up.
    ///
    /// # Errors
    ///
    /// Returns the first problem in it.
    ///
    /// # Panics
    ///
    /// Panics if [`Module::scenes`] does not list the name.
    pub fn scene(&self, name: &str) -> Result<Run, Problem> {
        let found = self.files[0].scenes.iter().find(|item| item.name == name);
        let Some(declared) = found else {
            panic!("there is no scene {name}");
        };
        scenes::build(self, declared)
    }

    /// Build every object and scene of the file, and return what is wrong.
    #[must_use]
    pub fn check(&self) -> Vec<Problem> {
        let objects = self.objects().filter_map(|name| self.object(name).err());
        let scenes = self.scenes().filter_map(|name| self.scene(name).err());
        let mut problems: Vec<Problem> = Vec::new();
        for problem in objects.chain(scenes) {
            // A scene fails again where an object that it uses already did.
            let place = |p: &Problem| (p.path.clone(), p.line, p.column);
            if !problems.iter().any(|known| place(known) == place(&problem)) {
                problems.push(problem);
            }
        }
        problems
    }

    /// Find an object that a file declares or imports.
    fn find(&self, file: usize, name: &str) -> Option<(usize, &ast::Object)> {
        let imports = self.files[file].imports.iter().copied();
        std::iter::once(file).chain(imports).find_map(|index| {
            let mut objects = self.files[index].objects.iter();
            Some((index, objects.find(|object| object.name == name)?))
        })
    }

    fn problem(&self, file: usize, declaration: &str, fault: Fault) -> Problem {
        self.files[file].problem(Some(declaration), fault)
    }
}

/// Say what stopped a run. If a value is missing that a scene can assume, say
/// how to write that.
#[must_use]
pub fn explain(error: &BlockError) -> String {
    let (material, property) = match error {
        BlockError::Material(MaterialError::MissingProperty { material, property }) => {
            (material, &**property)
        }
        BlockError::Material(MaterialError::OutOfApplicableRange { material, what, .. }) => {
            (material, what.rsplit(' ').next().unwrap_or(what))
        }
        _ => return error.to_string(),
    };
    let pairwise = PairProperty::ALL.iter().any(|p| p.as_str() == property);
    if !pairwise && !ASSUMABLE.contains(&property) {
        return error.to_string();
    }
    let unit = match canonical_unit_for(property) {
        None | Some("-") => String::new(),
        Some(unit) => format!("<{unit}>"),
    };
    let materials = material.replace(" + ", " and ");
    format!(
        "{error}\nif you know a value, add this to the scene: \
         assume {property} of {materials}: VALUE{unit}"
    )
}
