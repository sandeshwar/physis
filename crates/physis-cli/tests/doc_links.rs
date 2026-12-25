//! Checks relative links and `#anchor` links in the user-facing docs.
//!
//! Paths are resolved from `CARGO_MANIFEST_DIR` rather than the process working
//! directory so the test behaves the same under `cargo test --workspace` and
//! `cargo test -p physis-cli`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn collect_markdown_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries =
        fs::read_dir(dir).unwrap_or_else(|error| panic!("read {}: {error}", dir.display()));
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            collect_markdown_files(&path, out);
        } else if path.extension().is_some_and(|value| value == "md") {
            out.push(path);
        }
    }
}

/// Replaces inline code spans with spaces so links shown as code are ignored.
fn mask_inline_code(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut masked = chars.clone();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] != '`' {
            index += 1;
            continue;
        }
        let mut run = 0;
        while index + run < chars.len() && chars[index + run] == '`' {
            run += 1;
        }
        let mut end = index + run;
        let mut closing = None;
        while end < chars.len() {
            if chars[end] == '`' {
                let mut close_run = 0;
                while end + close_run < chars.len() && chars[end + close_run] == '`' {
                    close_run += 1;
                }
                if close_run == run {
                    closing = Some(end + close_run);
                    break;
                }
                end += close_run;
            } else {
                end += 1;
            }
        }
        if let Some(closing) = closing {
            for slot in masked.iter_mut().take(closing).skip(index) {
                *slot = ' ';
            }
            index = closing;
        } else {
            index += run;
        }
    }
    masked.into_iter().collect()
}

/// Returns the link destination following `](` at `start`.
fn link_destination(line: &str, start: usize) -> Option<String> {
    let rest = &line[start..];
    if !rest.starts_with("](") {
        return None;
    }
    let mut depth = 0usize;
    let mut end = None;
    for (offset, ch) in rest.char_indices().skip(1) {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(offset);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    let inner = rest[2..end].trim();
    if let Some(angle) = inner.strip_prefix('<') {
        return angle.find('>').map(|close| angle[..close].to_string());
    }
    Some(
        inner
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_string(),
    )
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && bytes[index + 1].is_ascii_hexdigit()
            && bytes[index + 2].is_ascii_hexdigit()
        {
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).expect("ascii hex");
            if let Ok(byte) = u8::from_str_radix(hex, 16) {
                out.push(byte);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_external(destination: &str) -> bool {
    let lower = destination.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:")
        || lower.starts_with("tel:")
        || lower.starts_with("ftp:")
        || destination.starts_with('/')
}

fn heading_slug(heading: &str) -> String {
    let mut slug = String::new();
    for ch in heading.trim().to_lowercase().chars() {
        if ch == ' ' || ch == '\t' {
            slug.push('-');
        } else if ch.is_alphanumeric() || ch == '-' || ch == '_' {
            slug.push(ch);
        }
    }
    slug
}

/// Collects the GitHub-style anchors for every ATX heading in a markdown file.
fn anchors(path: &Path) -> Vec<String> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut anchors = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut fence: Option<char> = None;

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(marker) = trimmed.chars().next().filter(|c| *c == '`' || *c == '~') {
            let run = trimmed.chars().take_while(|c| *c == marker).count();
            if run >= 3 {
                match fence {
                    Some(active) if active == marker => fence = None,
                    None => fence = Some(marker),
                    _ => {}
                }
                continue;
            }
        }
        if fence.is_some() {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix('#') else {
            continue;
        };
        let marks = 1 + rest.chars().take_while(|c| *c == '#').count();
        if !(1..=6).contains(&marks) {
            continue;
        }
        let heading = rest
            .trim_start_matches('#')
            .trim()
            .trim_end_matches('#')
            .trim();
        let base = heading_slug(heading);
        let count = counts.entry(base.clone()).or_insert(0);
        let anchor = if *count == 0 {
            base.clone()
        } else {
            format!("{base}-{count}")
        };
        *count += 1;
        anchors.push(anchor);
    }
    anchors
}

#[test]
fn relative_and_anchor_links_resolve() {
    let root = workspace_root();
    let mut files = Vec::new();
    for name in ["README.md", "CHANGELOG.md"] {
        files.push(root.join(name));
    }
    collect_markdown_files(&root.join("docs"), &mut files);
    collect_markdown_files(&root.join("examples"), &mut files);
    files.sort();

    let mut broken = Vec::new();
    let mut checked = 0usize;

    for file in &files {
        let text = fs::read_to_string(file)
            .unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
        let shown = file
            .strip_prefix(&root)
            .unwrap_or(file)
            .display()
            .to_string();
        let mut fence: Option<char> = None;

        for (index, line) in text.lines().enumerate() {
            let line_number = index + 1;
            let trimmed = line.trim_start();
            if let Some(marker) = trimmed.chars().next().filter(|c| *c == '`' || *c == '~') {
                let run = trimmed.chars().take_while(|c| *c == marker).count();
                if run >= 3 {
                    match fence {
                        Some(active) if active == marker => fence = None,
                        None => fence = Some(marker),
                        _ => {}
                    }
                    continue;
                }
            }
            if fence.is_some() {
                continue;
            }

            let masked = mask_inline_code(line);
            let mut search = 0usize;
            while let Some(found) = masked[search..].find("](") {
                let start = search + found;
                search = start + 2;
                let Some(destination) = link_destination(line, start) else {
                    continue;
                };
                if destination.is_empty() || is_external(&destination) {
                    continue;
                }
                checked += 1;

                let (path_part, fragment) = match destination.split_once('#') {
                    Some((path, fragment)) => (path, Some(fragment)),
                    None => (destination.as_str(), None),
                };
                let path_part = path_part.split('?').next().unwrap_or_default();
                let target = if path_part.is_empty() {
                    file.clone()
                } else {
                    let decoded = percent_decode(path_part);
                    file.parent().expect("parent").join(decoded)
                };
                if !target.exists() {
                    broken.push(format!(
                        "{shown}:{line_number}: missing target `{destination}`"
                    ));
                    continue;
                }
                if let Some(fragment) = fragment {
                    if fragment.is_empty() {
                        continue;
                    }
                    let fragment = percent_decode(fragment);
                    if target.extension().is_some_and(|value| value == "md") {
                        let slugs = anchors(&target);
                        if !slugs.iter().any(|slug| slug == &fragment) {
                            let resolved = target.canonicalize().unwrap_or_else(|_| target.clone());
                            broken.push(format!(
                                "{shown}:{line_number}: missing anchor `#{fragment}` in `{}`",
                                resolved.strip_prefix(&root).unwrap_or(&resolved).display()
                            ));
                        }
                    }
                }
            }
        }
    }

    assert!(checked > 0, "no relative links were found to check");
    assert!(
        broken.is_empty(),
        "broken documentation links:\n{}",
        broken.join("\n")
    );
}
