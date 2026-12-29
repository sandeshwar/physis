#!/usr/bin/env bash
# Re-run the deterministic, printed subset of docs/claims-audit.md and fail if
# any documented value no longer matches the tree.
#
# This is NOT full coverage of the audit's verified rows. Only the rows wired
# to a check_sed below are checked; the script prints checked-vs-verified
# coverage at the end (see docs/claims-audit.md "Checking the claims guard"
# for what is and is not covered). It exits 2 in preflight if a guard names a
# row that is missing or whose status is not `verified`.
#
# Expected values are read from the "Documented value" column of the audit
# table, so editing a claim to a wrong value makes this script exit non-zero.
# Hardware-dependent and unguarded claims are intentionally not checked here;
# see the audit page for their status.

set -euo pipefail

cd "$(dirname "$0")/.."
AUDIT=docs/claims-audit.md
CACHE="$(mktemp -d)"
trap 'rm -rf "$CACHE"' EXIT

fail=0
checked=0

doc_value() {
    local id="$1"
    local row
    row="$(grep -E "^\| ${id} \|" "$AUDIT" | head -n1)"
    if [ -z "$row" ]; then
        echo "check-claims: row $id not found in $AUDIT" >&2
        exit 2
    fi
    printf '%s\n' "$row" \
        | awk -F'|' '{gsub(/^ +| +$/, "", $4); print $4}' \
        | tr -d '`' \
        | grep -oE '[-+]?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?' \
        | head -n1
}

run_cached() {
    local name="$1"
    local command="$2"
    local out="$CACHE/$name"
    if ! eval "$command" >"$out" 2>&1; then
        echo "check-claims: command failed: $command" >&2
        tail -n 20 "$out" >&2
        fail=1
    fi
}

# check_sed ID CACHE_NAME SED_PATTERN TOLERANCE abs|rel
check_sed() {
    local id="$1"
    local name="$2"
    local pattern="$3"
    local tolerance="$4"
    local kind="$5"
    local doc measured
    doc="$(doc_value "$id")"
    measured="$(sed -nE "s#.*${pattern}.*#\\1#p" "$CACHE/$name" | tail -n1)"
    checked=$((checked + 1))
    if [ -z "$measured" ]; then
        echo "FAIL $id: no value matched in command output (documented $doc)" >&2
        fail=1
        return
    fi
    if ! awk -v d="$doc" -v m="$measured" -v t="$tolerance" -v k="$kind" '
        BEGIN {
            diff = d - m; if (diff < 0) diff = -diff
            if (k == "rel") {
                base = d < 0 ? -d : d
                ok = diff <= t * base + 1e-300
            } else {
                ok = diff <= t
            }
            exit(ok ? 0 : 1)
        }'; then
        echo "STALE $id: documented $doc, tree produces $measured (tolerance $tolerance $kind)" >&2
        fail=1
    fi
}

# Preflight: every guard must name a row that exists and is marked verified.
preflight=0
while read -r id; do
    [ -n "$id" ] || continue
    row="$(grep -E "^\| ${id} \|" "$AUDIT" | head -n1 || true)"
    if [ -z "$row" ]; then
        echo "check-claims: guard $id has no row in $AUDIT" >&2
        exit 2
    fi
    status="$(printf '%s\n' "$row" | awk -F'|' '{s=$(NF-1); gsub(/^ +| +$/, "", s); print s}')"
    if [ "$status" != "verified" ]; then
        echo "check-claims: guard $id has status '$status', not verified" >&2
        exit 2
    fi
    preflight=$((preflight + 1))
done < <(grep '^check_sed ' "$0" | awk '{print $2}' | sort -u)

cargo build --quiet -p physis-cli

run_cached bench "cargo run --quiet -p xtask -- bench"

run_cached check2d "./target/debug/physis check examples/hot_sphere_2d.phys"
run_cached checktissue "./target/debug/physis check examples/tissue_oxygen_2d.phys"
run_cached checkcap "./target/debug/physis check examples/capillary_o2.phys"
run_cached check3d "./target/debug/physis check examples/hot_sphere_3d.phys"
run_cached checkconduction "./target/debug/physis check examples/conduction_2d.phys"
run_cached checksoft "./target/debug/physis check examples/soft_block_2d.phys"
run_cached checktissue3d "./target/debug/physis check examples/tissue_oxygen_3d.phys"
run_cached checkbar "./target/debug/physis check examples/soft_bar_yield_3d.phys"
run_cached checkfluid "./target/debug/physis check examples/soft_block_fluid_3d.phys"
run_cached checkphases "./target/debug/physis check examples/thermal_phases_2d.phys"
run_cached checkphases3d "./target/debug/physis check examples/thermal_phases_3d.phys"

run_cached cli2d "./target/debug/physis run examples/hot_sphere_2d.phys --backend cpu"
run_cached cli3d "./target/debug/physis run examples/hot_sphere_3d.phys --backend cpu"
run_cached clitissue "./target/debug/physis run examples/tissue_oxygen_2d.phys --backend cpu"
run_cached clitissue3d "./target/debug/physis run examples/tissue_oxygen_3d.phys --backend cpu"
run_cached cli3dcoupled "./target/debug/physis run examples/hot_sphere_3d.phys --grid 32 --backend cpu"
run_cached tile2d "./target/debug/physis run examples/conduction_2d.phys --tiles 4 4 --backend cpu"
run_cached amr2d "./target/debug/physis run examples/conduction_2d.phys --amr --backend cpu"
run_cached mpmcli "./target/debug/physis run examples/soft_block_2d.phys"
run_cached softbar "./target/debug/physis run examples/soft_bar_yield_3d.phys"
run_cached softfluid "./target/debug/physis run examples/soft_block_fluid_3d.phys"
run_cached cliphases "./target/debug/physis run examples/thermal_phases_2d.phys --backend cpu"
run_cached cliphases3d "./target/debug/physis run examples/thermal_phases_3d.phys --backend cpu"

run_cached mpm "cargo test --quiet -p physis-mpm --test free_fall --test wave_speed --test energy --test mass -- --nocapture"
run_cached mpmmat "cargo test --quiet -p physis-mpm --test material_3d -- --nocapture"
run_cached scale "cargo test --quiet -p physis-scale --test coarse --test zoom --test upscale -- --nocapture"
run_cached scale3d "cargo test --quiet -p physis-scale --test upscale3d --test zoom3d -- --nocapture"
run_cached space "cargo test --quiet -p physis-space --test conservation --test hierarchy -- --nocapture"
run_cached spacewake "cargo test --quiet -p physis-space --test sleep_wake -- --nocapture"
run_cached space3d "cargo test --quiet -p physis-space --test refine3d -- --nocapture"
run_cached surrogate "cargo test --quiet -p physis-surrogate --test acceptance -- --nocapture"
run_cached surr3d "cargo test --quiet -p physis-surrogate --test three_d -- --nocapture"
run_cached io "cargo test --quiet -p physis-io --test export -- --nocapture"
run_cached gpumetal "cargo test --quiet -p physis-gpu --test metal_stencil -- --nocapture"
run_cached gputs "cargo test --quiet -p physis-gpu --test transport -- --nocapture"
run_cached gpuds "cargo test --quiet -p physis-gpu --test ds_precision -- --nocapture"
run_cached proj3dc "cargo test --quiet -p physis-gpu --test projection3d_coarse -- --nocapture"
run_cached cavity "cargo test --quiet -p physis-discir --test flow_cavity -- --nocapture"
run_cached flow3dp "cargo test --quiet -p physis-discir --test flow3d_pressure -- --nocapture"
run_cached tau3d "cargo test --quiet -p physis-reaction --test spatial3d_tau -- --nocapture"
run_cached gpu2d "cargo test --quiet -p physis-cli --test acceptance gpu_backend_runs_the_example_and_agrees_with_the_cpu -- --nocapture"
run_cached inflow2d "cargo test --quiet -p physis-discir --test inflow_outflow_channel -- --nocapture"
run_cached ioflow3d "cargo test --quiet -p physis-discir --test flow3d_inflow -- --nocapture"
run_cached duct3d "cargo test --quiet -p physis-discir --test flow3d_duct -- --nocapture"
run_cached poisson3d "cargo test --quiet -p physis-discir --test poisson3d_order -- --nocapture"
run_cached heat3d "cargo test --quiet -p physis-discir --test heat3d_mode -- --nocapture"
run_cached dvd "cargo test --quiet -p physis-discir --test natural_convection_cavity -- --nocapture"
run_cached temporal "cargo test --quiet -p physis-discir --test mms_temporal -- --nocapture"
run_cached temporal3d "cargo test --quiet -p physis-discir --test mms_temporal3d -- --nocapture"
run_cached resample3d "cargo test --quiet -p physis-mpm --test resample3d -- --nocapture"
run_cached thresh3d "cargo test --quiet -p physis-reaction --test spatial3d_threshold -- --nocapture"
run_cached mms2d "cargo test --quiet -p physis-discir --test mms_coupled -- --nocapture"
run_cached mms3d "cargo test --quiet -p physis-discir --test mms_coupled3d -- --nocapture"
run_cached rb3d "cargo test --quiet -p physis-discir --test rayleigh_benard3d -- --nocapture"
run_cached cav3d "cargo test --quiet -p physis-discir --test flow3d_cavity -- --nocapture"
run_cached cavhi "cargo test --quiet -p physis-discir --test flow_cavity_high_re -- --nocapture"
run_cached cavhi1000 "cargo test --quiet -p physis-discir --test flow_cavity_high_re lid_driven_cavity_re1000_matches_ghia -- --nocapture"
run_cached nc3d "cargo test --quiet -p physis-discir --test natural_convection3d -- --nocapture"
run_cached mpmcouple "cargo test --quiet -p physis-mpm --test coupling3d -- --nocapture"
run_cached gpucoup "cargo test --quiet -p physis-gpu --test coupled_transport -- --nocapture --skip smooth"
run_cached gpucoupsmooth "cargo test --quiet -p physis-gpu --test coupled_transport coupled_step_matches_the_cpu_thermal_model_on_a_smooth_field -- --nocapture"
run_cached tissue3dtau "./target/debug/physis run examples/tissue_oxygen_3d.phys --spatial-tau --backend cpu"
run_cached astro "cargo test --quiet -p physis-sim --lib astro -- --nocapture"
run_cached react "cargo test --quiet -p physis-sim --lib reacting_flow -- --nocapture"

# docs/benchmarks.md baselines (deterministic CPU metrics from xtask bench)
check_sed B01 bench '"advection_2d_order": ([^,]+)' 0.2 abs
check_sed B02 bench '"advection_3d_order": ([^,]+)' 0.2 abs
check_sed B03 bench '"hot_sphere_energy_drift": ([^,]+)' 1e-12 abs
check_sed B04 bench '"tissue_oxygen_drift": ([^,]+)' 1e-12 abs
check_sed B05 bench '"mpm_wave_speed_error": ([^,]+)' 0.01 abs
check_sed B06 bench '"ssa_diffusion_length": ([^,]+)' 0.10 rel

# README.md and docs/architecture.md CLI numbers
check_sed R01 check2d 'ok: ([0-9]+) items' 0 abs
check_sed R02 checktissue 'ok: ([0-9]+) items' 0 abs
check_sed R03 checkcap 'ok: ([0-9]+) items' 0 abs
check_sed R04 check3d 'ok: ([0-9]+) items' 0 abs
check_sed R20 checkconduction 'ok: ([0-9]+) items' 0 abs
check_sed R24 checksoft 'ok: ([0-9]+) items' 0 abs
check_sed R25 mpmcli 'particles: ([0-9]+)' 0 abs
check_sed R26 mpmcli 'centre of mass height: ([-0-9.eE+]+) m' 1e-9 rel
check_sed R27 mpmcli 'centre of mass velocity: \([^,]+, ([-0-9.eE+]+),' 1e-9 rel
check_sed R28 mpmcli 'mass drift: [^ ]+ \(relative ([-0-9.eE+]+)\)' 1e-9 rel
check_sed R46 checkbar 'ok: ([0-9]+) items' 0 abs
check_sed R47 softbar 'particles: ([0-9]+)' 0 abs
check_sed R48 softbar 'peak mean von Mises stress: ([-0-9.eE+]+) Pa' 1e-9 rel
check_sed R49 softbar 'mass drift: [^ ]+ \(relative ([-0-9.eE+]+)\)' 1e-9 rel
check_sed R50 checkfluid 'ok: ([0-9]+) items' 0 abs
check_sed R51 softfluid 'particles: ([0-9]+)' 0 abs
check_sed R52 softfluid '^steps: ([0-9]+)' 0 abs
check_sed R53 softfluid '^terminal velocity: ([-0-9.eE+]+) m/s' 1e-9 rel
check_sed R54 softfluid 'relative error ([-0-9.eE+]+)%' 1e-9 rel
check_sed R55 softfluid 'mass drift: [^ ]+ \(relative ([-0-9.eE+]+)\)' 1e-9 rel
check_sed R56 checkphases 'ok: ([0-9]+) items' 0 abs
check_sed R57 cliphases '^steps: ([0-9]+)' 0 abs
check_sed R58 cliphases 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R59 cliphases 'water mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R60 checkphases3d 'ok: ([0-9]+) items' 0 abs
check_sed R61 cliphases3d '^steps: ([0-9]+)' 0 abs
check_sed R62 cliphases3d 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R63 cliphases3d 'water mean temperature: ([-0-9.eE+]+)' 1e-9 rel

check_sed R21 tile2d 'bricks: ([0-9]+) \(' 0 abs
check_sed R22 tile2d 'skipped brick-steps: ([0-9]+)' 0 abs
check_sed R23 tile2d 'energy drift: ([-0-9.eE+]+)' 0 abs

check_sed R06 cli2d 'steps: ([0-9]+)' 0 abs
check_sed R08 cli2d 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R09 cli2d 'water mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R10 cli2d 'peak upward velocity above sphere: ([-0-9.eE+]+)' 1e-9 rel
check_sed R14 cli3d 'grid: (80) x 80 x 80' 0 abs
check_sed R12 clitissue 'O2 supplied through wall: ([-0-9.eE+]+)' 1e-9 rel
check_sed R13 clitissue 'O2 consumed by respiration: ([-0-9.eE+]+)' 1e-9 rel
check_sed R15 cli3d 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed A03 cli2d 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed A04 cli2d 'peak upward velocity above sphere: ([-0-9.eE+]+)' 1e-9 rel
check_sed A05 cli2d 'pressure CG iterations per step: mean ([-0-9.eE+]+)' 1e-9 rel
check_sed A08 cli3d 'grid: (80) x 80 x 80' 0 abs
check_sed A09 cli3d 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed A10 clitissue 'grid: (31) x 31' 0 abs
check_sed A11 clitissue 'penetration depth: ([-0-9.eE+]+)' 1e-9 rel
check_sed A20 clitissue 'O2 wall flux: ([-0-9.eE+]+)' 1e-9 rel

# 3D wave: 7th example, spatial 3D solver, 3D coupled, adaptive conduction
check_sed R34 checktissue3d 'ok: ([0-9]+) items' 0 abs
check_sed R35 clitissue3d 'grid: (16) x 8 x 8' 0 abs
check_sed R36 clitissue3d '^steps: ([0-9]+)' 0 abs
check_sed R37 clitissue3d 'steady-state warm-up steps: ([0-9]+)' 0 abs
check_sed R38 clitissue3d 'O2 molecules before: ([0-9]+)' 0 abs
check_sed R39 clitissue3d 'O2 inflow through wall: ([0-9]+) molecules' 0 abs
check_sed R40 clitissue3d 'O2 consumed by respiration: ([0-9]+) molecules' 0 abs
check_sed R41 clitissue3d 'O2 molecules after: ([0-9]+)' 0 abs
check_sed R42 clitissue3d 'diffusion length: ([-0-9.eE+]+) m' 1e-9 rel
check_sed A32 clitissue3d 'O2 wall flux: ([-0-9.eE+]+) mol' 1e-9 rel
check_sed R43 cli3dcoupled 'sphere mean temperature: ([-0-9.eE+]+)' 1e-9 rel
check_sed R44 cli3dcoupled 'steps: ([0-9]+)' 0 abs
check_sed R45 cli3dcoupled 'max CFL: ([-0-9.eE+]+)' 1e-9 rel
check_sed A33 amr2d 'amr bricks: ([0-9]+) \(' 0 abs
check_sed A34 amr2d 'amr splits: ([0-9]+)' 0 abs
check_sed A35 amr2d 'energy drift: [^ ]+ \(relative ([-0-9.eE+]+)\)' 1e-9 rel
check_sed A30 cavity 'max absolute error: ([-0-9.eE+]+)' 1e-9 rel
check_sed A31 cavity 'cavity Re=100 n=32: ([0-9]+) steps' 0 abs
check_sed A28 flow3dp 'n=64.3: cold ([0-9]+)' 0 abs
check_sed A29 proj3dc 'coarse ([0-9]+) iters' 0 abs
check_sed M13 mpmmat 'first yield at τ_zz ([-0-9.eE+]+) Pa' 1e-9 rel
check_sed M14 mpmmat 'dissipation ([-0-9.eE+]+) J vs G_c' 1e-9 rel
check_sed S08 space3d 'refined: splits ([0-9]+) merges' 0 abs
check_sed K14 tau3d 'tau mean O2=([0-9.]+)' 1e-9 rel
check_sed P21 scale3d 'layered_x \(series along x\): rel err xx ([-0-9.eE+]+)' 1e-9 rel
check_sed Q22 surr3d 'worst 3D held-out error over the sweep: ([-0-9.eE+]+)' 1e-9 rel

# ADR 0013 MPM measurements
check_sed M01 mpm 'worst relative error = ([-0-9.eE+]+)' 0.05 rel
check_sed M02 mpm '\|x\| travelled = ([-0-9.eE+]+) m' 0.02 rel
check_sed M03 mpm 'relative error = ([-0-9.eE+]+)' 0.05 rel
check_sed M04 mpm 'worst stored-node gap ([-0-9.eE+]+)' 1e-12 abs
check_sed M05 mpm 'APIC +drift ([0-9.]+)%' 0.02 rel
check_sed M06 mpm 'half dt: ([0-9.]+)%' 0.02 rel
check_sed M07 mpm 'double cells: ([0-9.]+)%' 0.02 rel
check_sed M08 mpm 'PIC +drift ([0-9.]+)%' 0.02 rel
check_sed M10 mpm 'dilatational sqrt\(\(λ\+2μ\)/ρ\) = ([0-9.]+) m/s' 0.02 rel

# ADR 0010 renormalisation measurements
check_sed P08 scale 'scale ratio H/l = 4:.*coarse l2 = ([-0-9.eE+]+)' 0.02 rel
check_sed P09 scale 'scale ratio H/l = 16:.*coarse l2 = ([-0-9.eE+]+)' 0.02 rel
check_sed P10 scale 'fixed medium, grid ratio 4: coarse l2 = ([-0-9.eE+]+)' 0.02 rel
check_sed P11 scale 'zoom: 64 cells, [0-9]+ rounds, ([0-9]+) steps' 0.01 rel
check_sed P12 scale 'fine l2 [^;]*; ([0-9]+) steps' 0.01 rel
check_sed P13 scale '[0-9]+ steps; continuity ([-0-9.eE+]+)' 0.05 rel
check_sed P14 scale 'cell \(1, 1\): retired true, steps ([0-9]+)' 0 abs
check_sed P15 scale 'cell \(2, 1\): retired false, steps ([0-9]+)' 0 abs
check_sed P16 scale 'mean face mismatch ([-0-9.eE+]+)' 0.02 rel

# ADR 0014 surrogate measurements
check_sed Q01 surrogate 'loss ([-0-9.eE+]+) ->' 0.02 rel
check_sed Q05 surrogate 'max \|gap\| ([-0-9.eE+]+)' 0.02 rel
check_sed Q06 surrogate 'per step: mean ([-0-9.eE+]+)' 0.02 rel
check_sed Q07 surrogate 'worst ([-0-9.eE+]+) \(relative' 0.02 rel
check_sed Q09 surrogate 'identity baseline worst ([-0-9.eE+]+)' 0.02 rel
check_sed Q11 surrogate 'modes <=  2: accepted, rel L2 ([-0-9.eE+]+)' 0.02 rel
check_sed Q13 surrogate 'max\|T\| ratio ([-0-9.]+)' 0.01 rel
check_sed Q14 surrogate 'worst fix-up ([-0-9.eE+]+) %' 0.05 rel
check_sed Q15 surrogate 'worst field re-sum residue ([-0-9.eE+]+)' 0.05 rel
check_sed Q16 surrogate 'trajectory vs solver rel L2 ([-0-9.eE+]+)' 0.05 rel

# ADR 0012 export sizes
check_sed I01 io 'hotspot\.vti: ([0-9]+) bytes' 0 abs
check_sed I02 io 'hotspot-64\.png: ([0-9]+) bytes' 0 abs
check_sed I03 io 'hotspot-512\.png: ([0-9]+) bytes' 0 abs
check_sed I04 io 'frame-64\^3\.vti: ([0-9]+) bytes' 0 abs
check_sed I05 io 'series-of-10\.pvd: ([0-9]+) bytes' 0 abs
check_sed I06 io '10-frame series: ([0-9]+) bytes total' 0 abs
check_sed I07 io 'velocity-64\^3\.vti: ([0-9]+) bytes' 0 abs

# ADR 0006 / 0009 GPU precision measurements
check_sed G05 gpumetal 'max relative error after 50 steps: ([-0-9.eE+]+)' 0.05 rel
check_sed G18 gputs '500-step double-single vs f64 reference: ([-0-9.eE+]+)' 0.05 rel
check_sed G19 gputs '200-step mixed-bucket double-single vs f64 reference: ([-0-9.eE+]+)' 0.05 rel
check_sed D11 gpuds 'double-single after 500 steps: ([-0-9.eE+]+)' 0.05 rel

# ADR 0007 sparse space measurements
check_sed S02 space 'mixed-bucket relative mass drift: ([-0-9.eE+]+)' 0.02 rel
check_sed S05 spacewake 'sleep/wake run: ([0-9]+) intervals' 0 abs
check_sed S06 spacewake 'relative drift ([-0-9.eE+]+)' 0.05 rel
check_sed S07 space 'memory accounting: ([0-9]+) tiles' 0 abs

# ADR 0010 renormalisation measurements
check_sed P03 scale 'parallel laminate Kyy vs harmonic mean: ([-0-9.eE+]+)' 0.01 rel
check_sed P04 scale 'series laminate Kxx vs harmonic mean: ([-0-9.eE+]+)' 0.01 rel
check_sed P17 scale 'upscaled tensor worst flux residual: ([-0-9.eE+]+)' 0.1 rel
check_sed P18 scale 'zoom: .*continuity ([-0-9.eE+]+)' 0.05 rel

# ADR 0011 GPU run energy drift
check_sed H03 gpu2d 'GPU energy drift relative: ([-0-9.eE+]+)' 0.01 rel

# ADR 0013 MPM stencil arithmetic
check_sed M12 mpm 'cubic B-spline stencil work: ([-0-9.eE+]+)x' 0.02 rel

# ADR 0014 surrogate first-step defect
check_sed Q12 surrogate 'first-step conservation defect: ([-0-9.eE+]+)' 0.01 rel

# TVD advection, the 3D validation wave and --spatial-tau
check_sed T01 mms2d 'mean orders: velocity ([-0-9.eE+]+)' 0.01 abs
check_sed T02 mms2d 'mean orders: velocity [^,]+, temperature ([-0-9.eE+]+)' 0.01 abs
check_sed T03 mms3d '3D mean temperature order ([-0-9.eE+]+)' 0.01 abs
check_sed T04 rb3d 'interpolated critical Rayleigh number ([-0-9.eE+]+)' 0.01 rel
check_sed T05 cav3d 'mid-plane vs 2D max [^=]+= ([-0-9.eE+]+)' 0.01 abs
check_sed T06 cav3d '2D vs Ghia max [^=]+= ([-0-9.eE+]+)' 0.01 abs
check_sed T07 cav3d '3D vs Ghia max [^=]+= ([-0-9.eE+]+)' 0.01 abs
check_sed T08 cavhi 'cavity Re=400 n=32: ([0-9]+) steps' 0 abs
check_sed T09 cavhi 'cavity Re=1000 n=32: ([0-9]+) steps' 0 abs
check_sed T10 cavhi1000 'max absolute error: ([-0-9.eE+]+)' 0.01 abs
check_sed T11 nc3d 'Nusselt estimate: [0-9.]+ over the run, ([0-9.]+) over the last' 0.01 rel
check_sed T12 nc3d 'peak upward ([-0-9.eE+]+)' 0.01 rel
check_sed T13 mpmcouple 'measured terminal velocity = ([-0-9.eE+]+)' 1e-9 rel
check_sed T14 mpmcouple 'v_t [^;]+; sphere error ([0-9.]+)%' 1e-9 rel
check_sed T15 gpucoup '50-step coupled GPU vs CPU max relative difference: ([-0-9.eE+]+)' 0.05 rel
check_sed T16 gpucoupsmooth '50-step coupled GPU vs CPU max relative difference: ([-0-9.eE+]+)' 0.05 rel
check_sed T17 gpucoup '500-step coupled energy drift: ([-0-9.eE+]+)' 0.05 rel
check_sed T18 tissue3dtau 'diffusion length: ([-0-9.eE+]+) m' 1e-9 rel
check_sed T19 tissue3dtau 'diffusion length: .*error ([0-9.]+)%' 0.01 rel
check_sed T20 tissue3dtau 'O2 molecules before: ([0-9]+)' 0 abs
check_sed T21 tissue3dtau 'O2 inflow through wall: ([0-9]+) molecules' 0 abs
check_sed T22 tissue3dtau 'O2 outflow through wall: ([0-9]+) molecules' 0 abs
check_sed T23 tissue3dtau 'O2 consumed by respiration: ([0-9]+) molecules' 0 abs
check_sed T24 tissue3dtau 'O2 molecules after: ([0-9]+)' 0 abs

# docs/domains.md reviewed subset: astro and reacting flow (C4 precision rows)
check_sed DOM01 astro 'lane-emden n=1 first zero ([0-9.]+)' 1e-9 rel
check_sed DOM02 astro 'lane-emden n=1 at xi 3\.000000 theta [0-9.]+ exact sin/xi [0-9.]+ rel ([0-9.eE+-]+)' 1e-6 rel
check_sed DOM03 astro 'lane-emden n=3 first zero ([0-9.]+)' 1e-9 rel
check_sed DOM04 astro 'schwarzschild precession measured ([0-9.]+) rad/orbit' 1e-9 rel
check_sed DOM05 astro 'schwarzschild precession measured [0-9.]+ rad/orbit expected [0-9.]+ rel_err ([0-9.eE+-]+)' 1e-6 rel
check_sed DOM06 react 'inert heat proxy drift over 100 steps: ([0-9.eE+-]+)' 0.001 rel
check_sed DOM07 react 'measured flame speed ([0-9.]+) m/s' 0.001 rel
check_sed DOM08 react 'measured flame speed [0-9.]+ m/s, thermal theory estimate [0-9.]+ m/s, ratio ([0-9.]+)' 0.001 rel

# New benchmark baselines (deterministic CPU metrics)
check_sed B17 bench '"pressure_3d_warm_iterations": ([^,]+)' 0.5 abs
check_sed B18 bench '"cavity_2d_ghia_error": ([^,]+)' 0.001 abs
check_sed B19 bench '"conjugate_3d_temperature_error": ([^,]+)' 0.01 rel
check_sed B20 bench '"mms_coupled_velocity_order": ([^,]+)' 0.01 abs
check_sed B21 bench '"tau_leap_accuracy": ([^,]+)' 0.001 abs

# Newest validation wave
check_sed V01 inflow2d 'mid-channel L2 error vs analytic parabola: ([0-9.]+)%' 1e-4 abs
check_sed V02 inflow2d 'relative mismatch=([-0-9.eE+]+)' 0.05 rel
check_sed V03 inflow2d 'x = 1\.938: L2 error vs Poiseuille = ([0-9.]+)%' 1e-3 abs
check_sed V10 poisson3d '3D multigrid Poisson mean observed order ([-0-9.eE+]+)' 0.01 abs
check_sed V11 dvd 'natural convection Ra=1000 n=32: Nu=([0-9.]+)' 0.001 rel
check_sed V12 dvd 'natural convection Ra=10000 n=32: Nu=([0-9.]+)' 0.001 rel
check_sed V14 resample3d 'without resampling: max particle axis ([-0-9.eE+]+) m' 1e-6 rel
check_sed V15 temporal 'temporal orders \(fixed grid, vs dt=0\.00025\): u=\[([0-9.]+)' 0.01 abs
check_sed V16 temporal 'heun-only temporal orders: T=\[([0-9.]+)' 0.01 abs
check_sed V23 temporal3d 'temporal orders \(fixed grid, vs dt=0\.00025\): u=\[([0-9.]+)' 0.01 abs
check_sed V24 temporal3d 'heun-only 3d temporal orders: T=\[([0-9.]+)' 0.01 abs
check_sed V17 duct3d 'duct n=2x16x16: L2 error ([-0-9.eE+]+)%' 0.01 rel
check_sed V18 ioflow3d 'mid-channel L2 error ([-0-9.eE+]+)%' 0.01 rel
check_sed V19 thresh3d 'spread across thresholds .* \(([0-9.]+)% of the mean\)' 0.05 abs
check_sed V22 heat3d '3d heat mode observed order \(16->32\): ([-0-9.eE+]+)' 0.01 abs

if [ "$fail" -ne 0 ]; then
    echo "check-claims: FAILED ($checked claims checked)" >&2
    exit 1
fi
verified_total="$(grep -cE '^\| [A-Za-z0-9]+ \|.*\| verified \|$' "$AUDIT" || true)"
echo "check-claims: all $checked checked claims match $AUDIT"
echo "check-claims: coverage $checked of $verified_total verified rows ($preflight guard ids preflighted; unguarded and excluded rows are not checked; see $AUDIT)"
