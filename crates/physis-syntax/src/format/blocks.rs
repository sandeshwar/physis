//! Printing of `import`, `object` and `scene`.

use super::{INDENT, write_argument, write_expr, write_string};
use crate::ast::Binding;
use crate::ast::blocks::{Block, Connect, Let, ObjectEntry, PartDecl, SceneEntry};

pub(super) fn format_block(out: &mut String, block: &Block) {
    match block {
        Block::Import(import) => {
            out.push_str("import ");
            write_string(out, &import.path);
        }
        Block::Object(object) => {
            out.push_str("object ");
            out.push_str(&object.name);
            if !object.params.is_empty() {
                out.push('(');
                write_list(out, &object.params, write_binding);
                out.push(')');
            }
            write_lines(out, &object.entries, |out, entry| match entry {
                ObjectEntry::Let(entry) => write_let(out, entry),
                ObjectEntry::Piece(piece) => {
                    out.push_str("piece ");
                    out.push_str(&piece.name);
                    write_braces(out, &piece.entries);
                }
                ObjectEntry::Part(part) => write_part(out, "part ", part),
                ObjectEntry::Connect(connect) => write_connect(out, "connect ", connect),
                ObjectEntry::Hinge(hinge) => write_connect(out, "hinge ", hinge),
            });
        }
        Block::Scene(scene) => {
            out.push_str("scene ");
            out.push_str(&scene.name);
            out.push_str(" for ");
            write_expr(out, &scene.duration, 0);
            write_lines(out, &scene.entries, |out, entry| match entry {
                SceneEntry::Let(entry) => write_let(out, entry),
                SceneEntry::Setting(setting) => write_binding(out, setting),
                SceneEntry::Place(place) => {
                    write_part(out, "place ", &place.item);
                    out.push_str(" { ");
                    write_list(out, &place.entries, |out, entry| {
                        out.push_str(&entry.path.join("."));
                        out.push_str(": ");
                        write_expr(out, &entry.value, 0);
                    });
                    out.push_str(" }");
                }
                SceneEntry::Hinge(hinge) => {
                    out.push_str("hinge ");
                    out.push_str(&hinge.part.join("."));
                    out.push_str(" to ");
                    out.push_str(&hinge.base);
                    write_braces(out, &hinge.entries);
                }
                SceneEntry::Assume(assume) => {
                    out.push_str("assume ");
                    out.push_str(&assume.property);
                    out.push_str(" of ");
                    out.push_str(&assume.material);
                    if let Some(other) = &assume.other {
                        out.push_str(" and ");
                        out.push_str(other);
                    }
                    out.push_str(": ");
                    write_expr(out, &assume.value, 0);
                }
            });
        }
    }
}

/// ` { ... }` with one entry per line.
fn write_lines<T>(out: &mut String, entries: &[T], write: impl Fn(&mut String, &T)) {
    out.push_str(" {\n");
    for entry in entries {
        out.push_str(INDENT);
        write(out, entry);
        out.push('\n');
    }
    out.push('}');
}

fn write_list<T>(out: &mut String, entries: &[T], write: impl Fn(&mut String, &T)) {
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write(out, entry);
    }
}

fn write_binding(out: &mut String, binding: &Binding) {
    out.push_str(&binding.name);
    out.push_str(": ");
    write_expr(out, &binding.value, 0);
}

fn write_braces(out: &mut String, entries: &[Binding]) {
    out.push_str(" { ");
    write_list(out, entries, write_binding);
    out.push_str(" }");
}

fn write_connect(out: &mut String, word: &str, connect: &Connect) {
    out.push_str(word);
    out.push_str(&connect.part.join("."));
    out.push_str(" to ");
    out.push_str(&connect.base.join("."));
    write_braces(out, &connect.entries);
}

fn write_let(out: &mut String, entry: &Let) {
    out.push_str("let ");
    out.push_str(&entry.name);
    out.push_str(" = ");
    write_expr(out, &entry.value, 0);
}

fn write_part(out: &mut String, word: &str, part: &PartDecl) {
    out.push_str(word);
    out.push_str(&part.name);
    out.push_str(" = ");
    out.push_str(&part.object);
    if !part.args.is_empty() {
        out.push('(');
        write_list(out, &part.args, write_argument);
        out.push(')');
    }
}
