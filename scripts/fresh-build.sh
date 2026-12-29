#!/usr/bin/env bash
#
# Prove that a Physis checkout is self-sufficient: copy only the files a fresh
# clone would contain, build and test with a cold cargo target directory, then
# run the documented commands against the freshly built artifacts.
#
# The copy contains every tracked file plus untracked-but-not-ignored files, and
# never contains .git/ or target/. A build that needs local, ignored state (a
# stale artifact, a generated file, a previous build) fails here.
#
# Optional dependencies (cc for the C embedding example, python3 for the
# bindings, a compute adapter for the GPU commands) are reported and skipped
# when absent; everything else must pass.
#
# Usage: scripts/fresh-build.sh
#   KEEP_TEMP=1   keep the temporary copy and logs even on success

set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TMPROOT=$(mktemp -d "${TMPDIR:-/tmp}/physis-fresh.XXXXXX") || {
    echo "fresh-build: cannot create a temporary directory" >&2
    exit 2
}
WORK="$TMPROOT/work"
LOGS="$TMPROOT/logs"
DISK_LOG="$TMPROOT/disk-kb.log"
mkdir -p "$WORK" "$LOGS"

SAMPLER_PID=""
STAGE_LOG=""
STAGE_STATUS=0
FAILED=0
STAGE_COUNT=0
SKIPS=()

now() {
    perl -MTime::HiRes=time -e 'printf("%.3f\n", time)' 2>/dev/null || date +%s
}

elapsed() {
    awk -v start="$1" -v end="$2" 'BEGIN { printf "%.2f", end - start }'
}

cleanup() {
    if [ -n "$SAMPLER_PID" ]; then
        kill "$SAMPLER_PID" 2>/dev/null
        wait "$SAMPLER_PID" 2>/dev/null
        SAMPLER_PID=""
    fi
    if [ "$FAILED" -eq 0 ] && [ "${KEEP_TEMP:-0}" != "1" ]; then
        rm -rf "$TMPROOT"
    fi
}
trap cleanup EXIT

slug() {
    printf '%s' "$1" | tr ' /:`()<>,.' '__________' | sed 's/__*/_/g; s/_$//'
}

dump_log() {
    local lines
    lines=$(wc -l <"$STAGE_LOG" 2>/dev/null | tr -d ' ')
    if [ -z "$lines" ]; then
        echo "(no log was written)"
    elif [ "$lines" -le 2000 ]; then
        cat "$STAGE_LOG"
    else
        echo "(log is $lines lines; showing the first 200 and last 400)"
        head -n 200 "$STAGE_LOG"
        echo "..."
        tail -n 400 "$STAGE_LOG"
    fi
}

fail_stage() {
    local name="$1" want="$2" status="$3" command="$4"
    echo
    echo "=================================================================="
    echo "FAILED: $name"
    echo "expected exit status $want, got $status"
    echo "command: $command"
    echo "working directory: $WORK"
    echo "full log: $STAGE_LOG"
    echo "---------------- command output ----------------"
    dump_log
    echo "------------------------------------------------------------------"
    FAILED=1
    exit 1
}

assert_fail() {
    local what="$1"
    echo
    echo "=================================================================="
    echo "FAILED: $what"
    echo "full log: $STAGE_LOG"
    echo "---------------- command output ----------------"
    dump_log
    echo "------------------------------------------------------------------"
    FAILED=1
    exit 1
}

# Run a command as a stage and require an exact exit status.
stage_status() {
    local name="$1" want="$2"
    shift 2
    local command="$*"
    STAGE_LOG="$LOGS/$(slug "$name").log"
    STAGE_COUNT=$((STAGE_COUNT + 1))
    local started ended
    started=$(now)
    "$@" >"$STAGE_LOG" 2>&1
    STAGE_STATUS=$?
    ended=$(now)
    if [ "$STAGE_STATUS" -ne "$want" ]; then
        fail_stage "$name" "$want" "$STAGE_STATUS" "$command"
    fi
    printf '[ok] %-52s %7ss\n' "$name" "$(elapsed "$started" "$ended")"
}

stage() {
    stage_status "$1" 0 "${@:2}"
}

# Run a stage but leave the status to the caller (for optional dependencies).
try_stage() {
    local name="$1"
    shift
    local command="$*"
    STAGE_LOG="$LOGS/$(slug "$name").log"
    STAGE_COUNT=$((STAGE_COUNT + 1))
    local started ended
    started=$(now)
    "$@" >"$STAGE_LOG" 2>&1
    STAGE_STATUS=$?
    ended=$(now)
    printf '[--] %-52s %7ss (exit %s)\n' "$name" "$(elapsed "$started" "$ended")" "$STAGE_STATUS"
}

skip() {
    local name="$1" reason="$2"
    SKIPS+=("$name: $reason")
    printf '[skip] %s (%s)\n' "$name" "$reason"
}

require_line() {
    local what="$1" text="$2"
    if ! grep -qF -- "$text" "$STAGE_LOG"; then
        assert_fail "$what: output does not contain: $text"
    fi
}

require_nonempty() {
    local what="$1"
    if [ ! -s "$STAGE_LOG" ]; then
        assert_fail "$what: command produced no output"
    fi
}

# Every non-empty line of $2 must appear in the current stage output. Lines
# starting with `elapsed:` are wall-clock and therefore allowed to differ.
require_documented_lines() {
    local what="$1" expected_file="$2" line
    [ -s "$expected_file" ] || assert_fail "$what: no documented lines were extracted"
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        case "$line" in
            elapsed:*) continue ;;
        esac
        require_line "$what" "$line"
    done <"$expected_file"
}

# First ```text block after a marker line in a Markdown file.
extract_text_block() {
    local file="$1" marker="$2" out="$3"
    awk -v marker="$marker" '
        index($0, marker) { seen = 1; next }
        seen && /^```text/ { inside = 1; next }
        inside && /^```/ { exit }
        inside { print }
    ' "$file" >"$out"
}

echo "fresh-build: Physis clean-build verification"
echo "repository: $REPO"
echo "commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host: $(uname -srm)"
echo "rustc: $(rustc --version 2>/dev/null || echo missing)"
echo "cargo: $(cargo --version 2>/dev/null || echo missing)"
echo "temp: $TMPROOT"
echo

if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    echo "fresh-build: $REPO is not a git checkout" >&2
    FAILED=1
    exit 2
fi

dirty=$(git -C "$REPO" status --porcelain 2>/dev/null)
if [ -n "$dirty" ]; then
    echo "note: the working tree has uncommitted changes; the copy uses their"
    echo "      current contents (a clean clone would contain only the commit)."
    echo
fi

# Sample the size of the temporary tree while the run proceeds.
(
    while :; do
        du -sk "$WORK" 2>/dev/null | awk '{ print $1 }' >>"$DISK_LOG"
        sleep 1
    done
) &
SAMPLER_PID=$!

run_started=$(now)

copy_tree() {
    git -C "$REPO" ls-files -z --cached --others --exclude-standard |
        tar -C "$REPO" --null -T - -cf - |
        tar -C "$WORK" -xf -
}
stage "copy worktree (no .git, no target)" copy_tree
[ ! -e "$WORK/.git" ] || assert_fail "the fresh copy contains .git"
[ ! -e "$WORK/target" ] || assert_fail "the fresh copy contains target/"
printf '     %s files, %s KiB\n' "$(find "$WORK" -type f | wc -l | tr -d ' ')" "$(du -sk "$WORK" | awk '{ print $1 }')"

export CARGO_TARGET_DIR="$WORK/target"
export CARGO_INCREMENTAL=0
export CARGO_TERM_COLOR=never
unset RUSTFLAGS
cd "$WORK" || {
    echo "fresh-build: cannot enter $WORK" >&2
    FAILED=1
    exit 2
}

stage "cargo build --workspace --locked" cargo build --workspace --locked
BIN="$CARGO_TARGET_DIR/debug/physis"
[ -x "$BIN" ] || assert_fail "cargo build did not produce $BIN"

stage "cargo clippy --workspace --all-targets -- -D warnings" \
    cargo clippy --workspace --all-targets -- -D warnings
stage "cargo fmt --all --check" cargo fmt --all --check
# The FFI host tests rebuild libphysis_ffi from two tests in one binary. The
# rebuild takes a cross-process lock keyed by the target directory and resolves
# the artifact only after it exists, so the tests keep the default parallelism.
stage "cargo test --workspace --locked" cargo test --workspace --locked

# --- documented checks -----------------------------------------------------

stage "README: cargo run -p physis-cli -- check (hot sphere)" \
    cargo run --quiet -p physis-cli -- check examples/hot_sphere_2d.phys
require_line "README check" "ok: 12 items"

stage "quickstart: cargo build -p physis-cli" cargo build -p physis-cli

for example in hot_sphere_2d:12 tissue_oxygen_2d:9 capillary_o2:8; do
    name=${example%:*}
    items=${example#*:}
    stage "quickstart: physis check $name.phys" "$BIN" check "examples/$name.phys"
    require_line "check $name" "ok: $items items"
done

stage "README: physis fmt hot_sphere_2d.phys" "$BIN" fmt examples/hot_sphere_2d.phys
require_nonempty "physis fmt"
"$BIN" fmt examples/hot_sphere_2d.phys >"$WORK/hot_sphere_2d.formatted.phys"
stage "quickstart: check the formatted module" "$BIN" check hot_sphere_2d.formatted.phys
require_line "formatted module" "ok: 12 items"

# --- documented runs -------------------------------------------------------

stage "quickstart: hot-sphere CPU run" \
    "$BIN" run examples/hot_sphere_2d.phys --backend cpu
extract_text_block "$WORK/docs/quickstart.md" "<!-- quickstart-run-output" \
    "$TMPROOT/quickstart-run.txt"
require_documented_lines "quickstart hot-sphere run" "$TMPROOT/quickstart-run.txt"
require_line "quickstart hot-sphere run" "elapsed:"

stage "examples: reaction CPU run (cargo run)" \
    cargo run --quiet -p physis-cli -- run examples/tissue_oxygen_2d.phys --backend cpu
extract_text_block "$WORK/examples/README.md" "<!-- examples-reaction-run-output" \
    "$TMPROOT/reaction-run.txt"
require_documented_lines "examples reaction run" "$TMPROOT/reaction-run.txt"

stage "quickstart: reaction --backend gpu keeps diffusion on the host" \
    "$BIN" run examples/tissue_oxygen_2d.phys --backend gpu
require_line "reaction --backend gpu" \
    "the reaction run keeps diffusion on the host because 961 cells is below the 65536 cell threshold where the device solve wins"

stage "quickstart: hot-sphere --steps 1" \
    "$BIN" run examples/hot_sphere_2d.phys --backend cpu --steps 1
require_line "--steps 1" "steps: 1"

stage "quickstart: hot-sphere --grid 48" \
    "$BIN" run examples/hot_sphere_2d.phys --backend cpu --grid 48
require_line "--grid 48" "grid: 48 x 48 cells"

stage "quickstart: hot-sphere --json --steps 1" \
    "$BIN" run examples/hot_sphere_2d.phys --backend cpu --steps 1 --json
require_line "--json" '"backend": "cpu"'
require_line "--json" '"grid": {"nx": 80, "ny": 80, "dx": 0.025}'

# The reader-created minimal module from the quickstart.
cat >"$WORK/minimal.phys" <<'PHYSIS'
domain Tank : Volume2D<m> [box: (0..1, 0..1), adaptive: 1cm..1cm]

material Water {
    rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)>
}

field T : Scalar<K> @Cell over Tank = 300.0<K>

law Heat(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
}
PHYSIS
stage "quickstart: check minimal.phys" "$BIN" check minimal.phys
require_line "minimal.phys" "ok: 4 items"
stage "quickstart: fmt minimal.phys" "$BIN" fmt minimal.phys
require_nonempty "fmt minimal.phys"

stage_status "examples: capillary_o2.phys is not lowered" 2 \
    "$BIN" run examples/capillary_o2.phys
require_line "capillary run" \
    'error: Tissue: domain type `SoftVolume3D` is not supported yet (only `Volume2D`)'

# --- GPU (skipped when no adapter exists) ----------------------------------

# Probe through the library independently of the two CLI reports. The
# published Metal snapshots are checked separately by docs_snippets.rs.
try_stage "GPU adapter selection" \
    cargo run --quiet --locked -p physis-gpu --example adapter
adapter_status=$STAGE_STATUS
if [ "$adapter_status" -eq 3 ]; then
    require_line "GPU adapter selection" "no usable GPU adapter"
elif [ "$adapter_status" -ne 0 ]; then
    fail_stage "GPU adapter selection" 0 "$adapter_status" "cargo run -p physis-gpu --example adapter"
else
    gpu_backend=$(grep -E '^backend: gpu \([[:alnum:]_]+\)$' "$STAGE_LOG") ||
        assert_fail "adapter probe did not identify a GPU backend"
fi

check_gpu_run() {
    local name="$1" example="$2" note="$3"
    try_stage "quickstart: $name" "$BIN" run "$example" --backend gpu --steps 1
    if [ "$STAGE_STATUS" -ne "$adapter_status" ]; then
        fail_stage "$name" "$adapter_status" "$STAGE_STATUS" \
            "$BIN run $example --backend gpu --steps 1"
    fi
    if [ "$STAGE_STATUS" -eq 3 ]; then
        require_line "$name" "no usable GPU adapter"
        skip "$name" "no usable GPU adapter (exit 3)"
    else
        grep -Fxq -- "$gpu_backend" "$STAGE_LOG" ||
            assert_fail "$name: expected $gpu_backend from adapter selection"
        require_line "$name" "$note"
    fi
}

check_gpu_run "hot-sphere --backend gpu" examples/hot_sphere_2d.phys \
    "the coupled run keeps the pressure projection on the host because 6400 cells is below the 65536 cell threshold where the device solve wins"
check_gpu_run "3D hot-sphere --backend gpu" examples/hot_sphere_3d.phys \
    "the 3D thermal step runs on the device"

# --- optional host paths ---------------------------------------------------

if command -v cc >/dev/null 2>&1; then
    stage "examples/embed: cargo build -p physis-ffi" cargo build -p physis-ffi
    if [ -f "$CARGO_TARGET_DIR/debug/libphysis_ffi.a" ]; then
        # The embedding README notes these extra libraries on Linux.
        embed_libs=""
        [ "$(uname -s)" = "Linux" ] && embed_libs="-lpthread -ldl -lm"
        stage "examples/embed: cc check.c" \
            cc -std=c11 -Wall -Wextra -I bindings/include examples/embed/check.c \
            "$CARGO_TARGET_DIR/debug/libphysis_ffi.a" $embed_libs -o "$CARGO_TARGET_DIR/physis-check"
        stage "examples/embed: run the C host" \
            ./target/physis-check examples/hot_sphere_2d.phys
        require_line "C host" "ok: no diagnostics (physis 0.2.0)"
    else
        skip "examples/embed" "cargo build did not produce libphysis_ffi.a"
    fi
else
    skip "examples/embed" "cc not found"
fi

if command -v python3 >/dev/null 2>&1; then
    lib=""
    for candidate in "$CARGO_TARGET_DIR/debug/libphysis_ffi.dylib" \
        "$CARGO_TARGET_DIR/debug/libphysis_ffi.so"; do
        if [ -f "$candidate" ]; then
            lib="$candidate"
            break
        fi
    done
    if [ -n "$lib" ]; then
        stage "bindings: python3 -m physis hot sphere" \
            env PYTHONPATH=bindings/python PHYSIS_LIB="$lib" \
            python3 -m physis examples/hot_sphere_2d.phys
        require_line "python bindings" "grid: 80 x 80 cells (0.025 m per cell)"
        require_line "python bindings" "mass drift: 0.0 (relative 0.0)"
    else
        skip "bindings: python3" "no libphysis_ffi shared library was built"
    fi
else
    skip "bindings: python3" "python3 not found"
fi

# --- benchmark baseline ----------------------------------------------------

stage "cargo run -p xtask -- bench --check" \
    cargo run -p xtask -- bench --check
require_line "xtask bench --check" "xtask bench --check: all metrics within their bands"

# --- report ----------------------------------------------------------------

run_ended=$(now)
sleep 0.2
du -sk "$WORK" 2>/dev/null | awk '{ print $1 }' >>"$DISK_LOG"
peak_kb=$(sort -n "$DISK_LOG" 2>/dev/null | tail -n 1)
[ -n "$peak_kb" ] || peak_kb=0
final_kb=$(du -sk "$WORK" 2>/dev/null | awk '{ print $1 }')
wall=$(elapsed "$run_started" "$run_ended")

warnings=""
for log in "$LOGS"/*.log; do
    found=$(grep -H '^warning' "$log" 2>/dev/null)
    [ -n "$found" ] || continue
    warnings="$warnings$found
"
done

echo
echo "=================================================================="
echo "fresh-build summary"
echo "  commit:      $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "  stages:      $STAGE_COUNT"
echo "  wall clock:  ${wall} s"
echo "  peak disk:   $((peak_kb / 1024)) MiB (copy + cold target dir)"
echo "  final disk:  $((final_kb / 1024)) MiB"
if [ -n "$warnings" ]; then
    echo "  warnings:"
    printf '%s' "$warnings" | sed 's/^/    /'
else
    echo "  warnings:    none"
fi
if [ "${#SKIPS[@]}" -gt 0 ]; then
    echo "  skipped:"
    for item in "${SKIPS[@]}"; do
        echo "    $item"
    done
else
    echo "  skipped:     none"
fi
echo "  logs:        $LOGS"
echo "=================================================================="
echo "fresh-build: every stage passed"
