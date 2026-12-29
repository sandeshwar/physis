#!/usr/bin/env python3
"""Validate the evidence registry slices and, optionally, merge them.

Run from the repository root:

    python3 scripts/check-evidence.py                 # validate (default)
    python3 scripts/check-evidence.py --check         # validate
    python3 scripts/check-evidence.py --write-registry
    python3 scripts/check-evidence.py --check --check-matrix
    python3 scripts/check-evidence.py --check --check-matrix --check-registry

Slices live in docs/evidence/*.json. The expected slices are equations,
physical, execution, constants and engineering. Missing expected slices are
reported by name (not a traceback) and are an error, so a registry is never
silently written from a partial set of slices. Extra *.json files in
docs/evidence/ are validated generically and included in the merge.
--check-registry additionally regenerates the merged registry in memory
and fails if docs/evidence-registry.json is missing or differs from it,
so a slice edit cannot land without regenerating the merged file.

Validation is schema/path/consistency only: this script does not run the
linked tests or the reproduce commands, and does not prove accuracy. It does
enforce that every entry states a validated `review_status`: only the 27
Wave-1 independently reviewed entries (EQ-01..EQ-05, PM-01..PM-12,
EX-01..EX-03, EN-01..EN-07; see docs/reviews/wave1-*.md) may be
`"independent"`; all other entries must be `"provisional"` (owner-assessed,
not independently reviewed). All slices must carry the same current audit
revision, and the merged registry must match the slices byte-for-byte.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "docs" / "evidence"
REGISTRY_PATH = ROOT / "docs" / "evidence-registry.json"
MATRIX_PATH = ROOT / "docs" / "capability-matrix.md"
MATRIX_REL = "docs/capability-matrix.md"
REGISTRY_REL = "docs/evidence-registry.json"
# Shared audit label for the current evidence review (2026-12-29 review at
# HEAD fc22a10 plus the working-tree fixes). Every slice must carry this
# revision; the merged registry takes its revision from the slices.
AUDIT_REVISION = "2026-12-29-review"
GENERATED_BY = "scripts/check-evidence.py --write-registry"

# slice name (file stem) -> ID prefix. Order is the reporting order for
# missing slices; validation itself is order-independent.
EXPECTED_SLICES = {
    "equations": "EQ-",
    "physical": "PM-",
    "execution": "EX-",
    "constants": "CONST-",
    "engineering": "EN-",
}
ENTRY_PREFIXES = ("EQ-", "PM-", "EX-", "EN-")
CONST_PREFIX = "CONST-"
EVIDENCE_LEVELS = {"E0", "E1", "E2", "E3", "E4", "E5", "Unassessed"}
REVIEW_STATUSES = {"independent", "provisional"}
# Wave-1 independent review coverage (docs/reviews/wave1-equations.md,
# wave1-physical.md, wave1-execution-engineering.md). Exactly these entries
# must be "independent"; every other entry must remain "provisional" until a
# review covering it is recorded and this table is updated.
WAVE1_REVIEWED = {
    "equations": [f"EQ-{i:02d}" for i in range(1, 6)],
    "physical": [f"PM-{i:02d}" for i in range(1, 13)],
    "execution": [f"EX-{i:02d}" for i in range(1, 4)],
    "engineering": [f"EN-{i:02d}" for i in range(1, 8)],
}
WAVE1_REVIEWED_IDS = frozenset(
    entry_id for ids in WAVE1_REVIEWED.values() for entry_id in ids
)

ENTRY_REQUIRED = [
    "id", "area", "evidence_level", "level_scope", "review_status",
    "formulation_doc", "tests", "reproduce", "limitations", "owner", "next_work",
]
CONSTANT_REQUIRED = [
    "id", "name", "symbol", "value", "unit", "uncertainty", "source",
    "code_locations", "notes",
]


def rel(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def is_nonempty(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(is_nonempty(item) for item in value)
    if isinstance(value, dict):
        return bool(value)
    return value is not None


def text_of(value):
    """Best-effort text for warnings (strings, lists of strings, dicts)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(text_of(item) for item in value)
    if isinstance(value, dict):
        return " ".join(text_of(v) for v in value.values())
    return "" if value is None else str(value)


def path_from_item(item):
    """Extract a filesystem path from a tests/code_locations element.

    Accepts a plain string, or a dict with a path/file entry. Returns None
    for a dict that carries no path (e.g. only a command/name), which the
    caller warns about instead of treating as a missing file.
    """
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("path", "file", "test", "location"):
            if isinstance(item.get(key), str) and item[key].strip():
                return item[key].strip()
    return None


def exists_on_disk(raw_path):
    path = Path(raw_path.strip())
    if path.is_absolute():
        return path.exists()
    # Paths are documented as repository-root relative. Accept a
    # docs-relative spelling as a fallback so e.g. "equations.md" in a
    # slice does not falsely fail against docs/equations.md.
    return (
        (ROOT / path).exists()
        or (EVIDENCE_DIR / path).exists()
        or (ROOT / "docs" / path).exists()
    )


def normalize_area(text):
    # [label](url) -> label, `code` -> code, **bold** -> bold.
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("`", "")
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = text.replace("*", "").replace("_", " ")
    return " ".join(text.lower().split())


def areas_match(left, right):
    a, b = normalize_area(left), normalize_area(right)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


class Checker:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.seen_ids = {}  # id -> first "file:id" location
        self.entries = []  # (file_rel, id, area) for matrix checking
        self.constants_count = 0
        self.entries_count = 0
        self.slices = {}  # stem -> parsed object (present, parsed slices)
        self.review_counts = {"independent": 0, "provisional": 0}

    def error(self, location, message):
        self.errors.append(f"{location}: {message}")
        print(f"ERROR {location}: {message}", file=sys.stderr)

    def warn(self, location, message):
        self.warnings.append(f"{location}: {message}")
        print(f"WARN {location}: {message}", file=sys.stderr)

    def check_id(self, location, raw_id, expected_prefixes):
        """Validate one id; returns a display id for messages."""
        display = raw_id if isinstance(raw_id, str) and raw_id else "<no-id>"
        loc = f"{location}:{display}"
        if not isinstance(raw_id, str) or not raw_id.strip():
            self.error(loc, "id must be a non-empty string")
            return display
        if raw_id in self.seen_ids:
            self.error(
                loc,
                f"duplicate id (first seen at {self.seen_ids[raw_id]})",
            )
        else:
            self.seen_ids[raw_id] = loc
        if not any(raw_id.startswith(p) for p in expected_prefixes):
            self.error(
                loc,
                "id must start with one of "
                + ", ".join(expected_prefixes)
                + f" (got {raw_id!r})",
            )
        return display

    def validate_entry(self, file_rel, slice_name, index, entry):
        if not isinstance(entry, dict):
            self.error(f"{file_rel}:<index {index}>", "entry must be an object")
            return
        raw_id = entry.get("id")
        display = raw_id if isinstance(raw_id, str) and raw_id else f"<index {index}>"
        loc = f"{file_rel}:{display}"

        for key in ENTRY_REQUIRED:
            if key not in entry:
                self.error(loc, f"missing required key {key!r}")

        expected = (EXPECTED_SLICES[slice_name],) if slice_name in EXPECTED_SLICES else ENTRY_PREFIXES
        if slice_name == "constants":
            expected = (CONST_PREFIX,)
        self.check_id(file_rel, raw_id, expected)

        area = entry.get("area")
        if "area" in entry:
            if not is_nonempty(area) or not isinstance(area, str):
                self.error(loc, "area must be a non-empty string")
            else:
                self.entries.append((file_rel, display, area))

        level = entry.get("evidence_level")
        if "evidence_level" in entry and level not in EVIDENCE_LEVELS:
            self.error(
                loc,
                f"evidence_level must be one of {sorted(EVIDENCE_LEVELS)} "
                f"(got {level!r})",
            )
        if level in ("E4", "E5"):
            limitations = text_of(entry.get("limitations")).lower()
            if not limitations.strip() or (
                "measurement" not in limitations and "review" not in limitations
            ):
                self.warn(
                    loc,
                    f"{level} entry: limitations must be non-empty and mention "
                    "measurements/review",
                )

        status = entry.get("review_status")
        if "review_status" in entry:
            if not isinstance(status, str) or status not in REVIEW_STATUSES:
                self.error(
                    loc,
                    f"review_status must be one of {sorted(REVIEW_STATUSES)} "
                    f"(got {status!r})",
                )
            else:
                expected_status = (
                    "independent"
                    if isinstance(raw_id, str) and raw_id in WAVE1_REVIEWED_IDS
                    else "provisional"
                )
                if status != expected_status:
                    if expected_status == "provisional":
                        self.error(
                            loc,
                            "review_status 'independent' is reserved for the 27 "
                            "Wave-1 reviewed entries (EQ-01..05, PM-01..12, "
                            "EX-01..03, EN-01..07); this entry has no independent "
                            "review recorded",
                        )
                    else:
                        self.error(
                            loc,
                            "Wave-1 independently reviewed entry must have "
                            "review_status 'independent'",
                        )
                self.review_counts[status] += 1

        for key in ("level_scope", "limitations", "next_work"):
            if level in ("E4", "E5") and key == "limitations":
                continue  # already warned above with the specific reason
            if key in entry and not is_nonempty(entry.get(key)):
                self.warn(loc, f"{key!r} is present but empty")

        owner = entry.get("owner")
        if "owner" in entry and not is_nonempty(owner):
            self.error(loc, "owner must be a non-empty string (workstream role)")

        if not is_nonempty(entry.get("reproduce")):
            if "reproduce" in entry:
                self.error(loc, "reproduce must be non-empty")

        doc = entry.get("formulation_doc")
        if "formulation_doc" in entry:
            if not isinstance(doc, str) or not doc.strip():
                self.error(loc, "formulation_doc must be a non-empty path string")
            elif not exists_on_disk(doc):
                self.error(loc, f"formulation_doc does not exist: {doc}")

        tests = entry.get("tests")
        if "tests" in entry:
            if not isinstance(tests, list):
                self.error(loc, "tests must be a list of paths")
            else:
                if not tests:
                    self.warn(loc, "tests is empty")
                for item in tests:
                    p = path_from_item(item)
                    if p is None:
                        self.warn(loc, f"tests entry has no path to check: {item!r}")
                    elif not p:
                        self.error(loc, "tests entry path is empty")
                    elif not exists_on_disk(p):
                        self.error(loc, f"tests path does not exist: {p}")

    def validate_constant(self, file_rel, index, constant):
        if not isinstance(constant, dict):
            self.error(f"{file_rel}:<index {index}>", "constant must be an object")
            return
        raw_id = constant.get("id")
        display = raw_id if isinstance(raw_id, str) and raw_id else f"<index {index}>"
        loc = f"{file_rel}:{display}"

        for key in CONSTANT_REQUIRED:
            if key not in constant:
                self.error(loc, f"missing required key {key!r}")

        self.check_id(file_rel, raw_id, (CONST_PREFIX,))

        if "value" in constant and constant.get("value") is None:
            self.error(loc, "value must not be null")
        for key in ("name", "symbol", "unit", "source"):
            if key in constant and not is_nonempty(constant.get(key)):
                self.error(loc, f"{key!r} must be a non-empty string")
        for key in ("uncertainty", "notes"):
            if key in constant and constant.get(key) is not None and not is_nonempty(constant.get(key)):
                self.warn(loc, f"{key!r} is present but empty")

        locations = constant.get("code_locations")
        if "code_locations" in constant:
            if not isinstance(locations, list):
                self.error(loc, "code_locations must be a list of paths")
            else:
                if not locations:
                    self.warn(loc, "code_locations is empty")
                for item in locations:
                    raw = path_from_item(item)
                    if raw is None:
                        self.warn(loc, f"code_locations entry has no path to check: {item!r}")
                        continue
                    if "://" in raw:
                        self.warn(loc, f"code_location looks like a URL, not checked: {raw}")
                        continue
                    p = raw.split(":", 1)[0].strip()
                    if not p:
                        self.error(loc, f"code_location path is empty: {raw!r}")
                    elif not exists_on_disk(p):
                        self.error(loc, f"code_location path does not exist: {p} (from {raw!r})")

    def load_and_validate(self):
        files = []
        if EVIDENCE_DIR.is_dir():
            files = sorted(EVIDENCE_DIR.glob("*.json"))
        present_stems = {p.stem for p in files}
        for stem in EXPECTED_SLICES:
            if stem not in present_stems:
                self.error(
                    f"docs/evidence/{stem}.json",
                    f"missing slice file docs/evidence/{stem}.json "
                    "(expected slices: " + ", ".join(
                        f"docs/evidence/{s}.json" for s in EXPECTED_SLICES
                    ) + ")",
                )

        for path in files:
            file_rel = rel(path)
            stem = path.stem
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self.error(file_rel, f"invalid JSON: {exc}")
                print(f"{file_rel}: slice={stem} entries=0 constants=0 (unparsed)")
                continue
            if not isinstance(obj, dict):
                self.error(file_rel, "top level must be a JSON object")
                print(f"{file_rel}: slice={stem} entries=0 constants=0 (unparsed)")
                continue
            self.slices[stem] = obj

            for key in ("slice", "revision"):
                if key not in obj:
                    self.error(file_rel, f"missing required slice key {key!r}")
            if "slice" in obj and obj.get("slice") != stem:
                self.error(
                    file_rel,
                    f"slice field {obj.get('slice')!r} does not match "
                    f"file name {stem!r}",
                )
            if "revision" in obj:
                revision = obj.get("revision")
                if not isinstance(revision, str) or not revision.strip():
                    self.error(file_rel, "revision must be a non-empty string")
                elif revision != AUDIT_REVISION:
                    self.error(
                        file_rel,
                        f"slice revision {revision!r} does not match the current "
                        f"audit revision {AUDIT_REVISION!r}; every slice must "
                        "share the same truthful audit label",
                    )

            n_entries = 0
            n_constants = 0
            if stem == "constants" or ("constants" in obj and "entries" not in obj):
                constants = obj.get("constants")
                if not isinstance(constants, list):
                    self.error(file_rel, "constants must be a list")
                else:
                    n_constants = len(constants)
                    for i, constant in enumerate(constants):
                        self.validate_constant(file_rel, i, constant)
            elif "entries" in obj:
                entries = obj.get("entries")
                if not isinstance(entries, list):
                    self.error(file_rel, "entries must be a list")
                else:
                    n_entries = len(entries)
                    for i, entry in enumerate(entries):
                        self.validate_entry(file_rel, stem, i, entry)
            else:
                self.error(
                    file_rel,
                    "slice has neither 'entries' nor 'constants' list",
                )

            self.entries_count += n_entries
            self.constants_count += n_constants
            print(f"{file_rel}: slice={stem} entries={n_entries} constants={n_constants}")

        missing_reviewed = sorted(WAVE1_REVIEWED_IDS - set(self.seen_ids))
        for entry_id in missing_reviewed:
            self.error(
                "docs/evidence",
                f"Wave-1 independently reviewed entry {entry_id} is missing "
                "from the slices",
            )
        return self.slices

    def check_matrix(self):
        if not MATRIX_PATH.is_file():
            self.error(MATRIX_REL, f"missing file {MATRIX_REL}")
            return 0
        matrix_areas = []
        in_area_table = False
        for line in MATRIX_PATH.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                in_area_table = False
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if not cells:
                continue
            first = cells[0]
            if first.lower() == "area":
                in_area_table = True
                continue
            if first and set(first) <= {"-", ":", " "}:
                continue  # separator row
            if in_area_table and first:
                matrix_areas.append(first)

        print(
            f"{MATRIX_REL}: matrix areas={len(matrix_areas)} "
            f"registry entries={len(self.entries)}"
        )
        for area in matrix_areas:
            if not any(areas_match(area, entry_area) for _, _, entry_area in self.entries):
                self.error(
                    MATRIX_REL,
                    f"matrix area has no registry entry: {area!r}",
                )
        for file_rel, entry_id, area in self.entries:
            # Engineering entries (EN-*) document process gates, not
            # capability-matrix physics/execution rows; they are exempt
            # from the reverse check by design (Wave 1 owner decision).
            # The forward check above still requires every matrix row
            # to have a registry entry.
            if entry_id.startswith("EN-"):
                continue
            if not any(areas_match(area, m) for m in matrix_areas):
                self.error(
                    f"{file_rel}:{entry_id}",
                    f"area has no capability-matrix row: {area!r}",
                )
        return len(matrix_areas)

    def registry_text(self):
        """Merged registry JSON exactly as --write-registry would write it."""
        ordered = {name: self.slices[name] for name in sorted(self.slices)}
        registry = {
            "revision": self.shared_revision(),
            "generated_by": GENERATED_BY,
            "slices": ordered,
        }
        return json.dumps(registry, indent=2, sort_keys=True) + "\n"

    def shared_revision(self):
        """Revision carried by all parsed slices (validated to be identical)."""
        revisions = {
            obj.get("revision")
            for obj in self.slices.values()
            if isinstance(obj, dict) and isinstance(obj.get("revision"), str)
        }
        if len(revisions) == 1:
            return next(iter(revisions))
        return AUDIT_REVISION

    def check_registry(self):
        """Fail unless the merged registry file matches the slices.

        Regenerates the merged JSON in memory (the same text
        --write-registry would write) and compares it byte-for-byte
        with the file on disk; a missing file is also an error.
        """
        if not REGISTRY_PATH.exists():
            self.error(
                REGISTRY_REL,
                "merged registry is missing; regenerate it with "
                "`python3 scripts/check-evidence.py --write-registry`",
            )
            return False
        actual = REGISTRY_PATH.read_text(encoding="utf-8")
        if actual != self.registry_text():
            detail = ""
            try:
                revision = json.loads(actual).get("revision")
                if revision != self.shared_revision():
                    detail = (
                        f" (registry revision {revision!r}, slices revision "
                        f"{self.shared_revision()!r})"
                    )
            except (json.JSONDecodeError, AttributeError):
                pass
            self.error(
                REGISTRY_REL,
                "merged registry differs from the slices in "
                "docs/evidence/" + detail + "; regenerate it with "
                "`python3 scripts/check-evidence.py --write-registry`",
            )
            return False
        return True

    def write_registry(self):
        ordered = {name: self.slices[name] for name in sorted(self.slices)}
        REGISTRY_PATH.write_text(self.registry_text(), encoding="utf-8")
        print(
            f"wrote {REGISTRY_REL}: {len(ordered)} slices "
            f"({self.entries_count} entries, {self.constants_count} constants)"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Validate docs/evidence/*.json slices (default/check), "
            "optionally merge them into docs/evidence-registry.json "
            "(--write-registry), and optionally cross-check areas against "
            "docs/capability-matrix.md (--check-matrix)."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the evidence slices (this is the default)",
    )
    parser.add_argument(
        "--write-registry",
        action="store_true",
        help=f"merge slices into {REGISTRY_REL} (refuses if validation fails)",
    )
    parser.add_argument(
        "--check-matrix",
        action="store_true",
        help=f"also verify every Area row in {MATRIX_REL} has a matching "
        "registry entry and vice versa (normalized whitespace, substring match)",
    )
    parser.add_argument(
        "--check-registry",
        action="store_true",
        help=f"also verify {REGISTRY_REL} matches the merged slices "
        "(fails if the file is missing or stale)",
    )
    args = parser.parse_args(argv)

    checker = Checker()
    checker.load_and_validate()

    matrix_areas = None
    if args.check_matrix:
        matrix_areas = checker.check_matrix()

    # Freshness gate: compare against the file as it stands unless
    # --write-registry will regenerate it below (then check after writing).
    if args.check_registry and not args.write_registry and not checker.errors:
        checker.check_registry()

    if checker.errors:
        if args.write_registry:
            print(
                "check-evidence: not writing registry because validation failed",
                file=sys.stderr,
            )
        print(
            f"check-evidence: FAILED ({len(checker.errors)} "
            f"{'error' if len(checker.errors) == 1 else 'errors'}, "
            f"{len(checker.warnings)} "
            f"{'warning' if len(checker.warnings) == 1 else 'warnings'})",
            file=sys.stderr,
        )
        return 1

    if args.write_registry:
        checker.write_registry()
        if args.check_registry:
            checker.check_registry()
            if checker.errors:
                print(
                    f"check-evidence: FAILED ({len(checker.errors)} "
                    f"{'error' if len(checker.errors) == 1 else 'errors'}, "
                    f"{len(checker.warnings)} "
                    f"{'warning' if len(checker.warnings) == 1 else 'warnings'})",
                    file=sys.stderr,
                )
                return 1

    summary = (
        f"OK: {checker.entries_count} entries, {checker.constants_count} constants "
        f"across {len(checker.slices)} slices, revision "
        f"{checker.shared_revision()}, review_status independent="
        f"{checker.review_counts['independent']} provisional="
        f"{checker.review_counts['provisional']}"
    )
    if matrix_areas is not None:
        summary += f", {matrix_areas} matrix areas checked"
    if args.check_registry:
        summary += f", {REGISTRY_REL} fresh"
    if args.write_registry:
        summary += f"; wrote {REGISTRY_REL}"
    print(summary)
    if checker.warnings:
        print(f"check-evidence: {len(checker.warnings)} warnings (see above)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
