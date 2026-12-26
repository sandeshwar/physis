#!/usr/bin/env bash
#
# Re-measure the end-to-end CPU-versus-GPU wall clocks quoted in
# docs/adr/0006-gpu-compute-model.md, docs/architecture.md and
# docs/benchmarks.md. Each run is the release CLI; the reported value is the
# best of RUNS runs because the GPU step is timing-sensitive.
#
# Usage: scripts/gpu-speedup.sh
#   RUNS=3           runs per case (default 3)
#   PHYSIS=<path>    CLI binary (default target/release/physis)

set -euo pipefail

cd "$(dirname "$0")/.."
RUNS=${RUNS:-3}
BIN=${PHYSIS:-target/release/physis}

if [[ ! -x "$BIN" ]]; then
    cargo build --release -p physis-cli
fi

elapsed_of() {
    local file=$1
    local value
    value=$(sed -nE 's/^elapsed: ([0-9.]+) s$/\1/p' "$file" | tail -n1)
    if [[ -z "$value" ]]; then
        echo "gpu-speedup: no elapsed line in $file" >&2
        exit 1
    fi
    printf '%s\n' "$value"
}

best_of() {
    local label=$1
    shift
    local best="" value tmp
    tmp=$(mktemp)
    for _ in $(seq "$RUNS"); do
        if ! "$@" >"$tmp" 2>/dev/null; then
            echo "gpu-speedup: $label failed" >&2
            cat "$tmp" >&2
            rm -f "$tmp"
            exit 1
        fi
        value=$(elapsed_of "$tmp")
        if [[ -z "$best" ]] || awk -v a="$value" -v b="$best" 'BEGIN { exit !(a < b) }'; then
            best=$value
        fi
    done
    rm -f "$tmp"
    printf '%s\n' "$best"
}

ratio() {
    awk -v cpu="$1" -v gpu="$2" 'BEGIN { printf "%.1f", cpu / gpu }'
}

# Runs the 2D coupled hot sphere, the 3D conduction hot sphere and the GPU
# thermal-only path with the pressure projection forced onto the host.
measure_case() {
    local name=$1 file=$2 grid=$3 steps=$4
    local cpu gpu mixed
    cpu=$(best_of "$name cpu" "$BIN" run "$file" --grid "$grid" --steps "$steps" --backend cpu)
    gpu=$(best_of "$name gpu" "$BIN" run "$file" --grid "$grid" --steps "$steps" --backend gpu)
    printf '%-18s cpu %8.3f s  gpu %8.3f s  speed-up %6sx\n' "$name" "$cpu" "$gpu" "$(ratio "$cpu" "$gpu")"
    if [[ "$name" == "2d-coupled"* ]]; then
        mixed=$(PHYSIS_GPU_PROJECTION_MIN_CELLS=999999999 \
            best_of "$name mixed" "$BIN" run "$file" --grid "$grid" --steps "$steps" --backend gpu)
        printf '%-18s mixed %8.3f s  device/mixed %6sx\n' "$name" "$mixed" "$(ratio "$mixed" "$gpu")"
    fi
}

# Runs the tiled and adaptive conduction paths at the benchmark sizes in
# docs/benchmarks.md. An empty grid uses the 3D example's default conduction
# grid, where the tiled and adaptive drivers are available.
measure_conduction_case() {
    local name=$1 file=$2 grid=$3 steps=$4
    shift 4
    local tiles=("$@")
    local grid_args=()
    if [[ -n "$grid" ]]; then
        grid_args=(--grid "$grid")
    fi
    local cpu gpu tiles_gpu amr_gpu amr_cpu
    cpu=$(best_of "$name dense cpu" "$BIN" run "$file" ${grid_args[@]+"${grid_args[@]}"} --steps "$steps" --backend cpu)
    gpu=$(best_of "$name dense gpu" "$BIN" run "$file" ${grid_args[@]+"${grid_args[@]}"} --steps "$steps" --backend gpu)
    tiles_gpu=$(best_of "$name tiled gpu" "$BIN" run "$file" ${grid_args[@]+"${grid_args[@]}"} --steps "$steps" \
        --tiles "${tiles[@]}" --backend gpu)
    amr_gpu=$(best_of "$name amr gpu" "$BIN" run "$file" ${grid_args[@]+"${grid_args[@]}"} --steps "$steps" \
        --amr --backend gpu)
    amr_cpu=$(best_of "$name amr cpu" "$BIN" run "$file" ${grid_args[@]+"${grid_args[@]}"} --steps "$steps" \
        --amr --backend cpu)
    printf '%-18s dense cpu %8.3f s  dense gpu %8.3f s  tiled gpu %8.3f s  amr gpu %8.3f s  amr cpu %8.3f s\n' \
        "$name" "$cpu" "$gpu" "$tiles_gpu" "$amr_gpu" "$amr_cpu"
}

measure_case "2d-coupled-256" examples/hot_sphere_2d.phys 256 2
measure_case "2d-coupled-512" examples/hot_sphere_2d.phys 512 2
measure_case "3d-96" examples/hot_sphere_3d.phys 96 2
measure_conduction_case "2d-tiled-amr-512" examples/conduction_2d.phys 512 3 4 4
measure_conduction_case "3d-tiled-amr-80" examples/hot_sphere_3d.phys "" 2 2 2 2
