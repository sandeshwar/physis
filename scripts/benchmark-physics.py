"""Independent solution checks and optional MuJoCo comparison. Python 3.9+."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def measured(call, repeats):
    call()
    samples = [call() for _ in range(repeats)]
    return {"seconds": statistics.median(samples), "min_seconds": min(samples)}


def flood(binary, n, repeats):
    # Ritter's dry-bed release at x = 4 m, t = 0.6 s. The heads of the
    # rarefaction and the wet front are still inside the domain.
    t = 0.6
    args = [binary, "simulate", "flood", "--duration", str(t), "--grid", str(n),
            "--upstream", "1", "--downstream", "0", "--frames", "1"]

    def solve():
        start = time.perf_counter()
        subprocess.run(args, stdout=subprocess.DEVNULL, check=True)
        return time.perf_counter() - start

    report = measured(solve, repeats)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "flood.csv"
        subprocess.run([*args, "--csv", path], stdout=subprocess.DEVNULL, check=True)
        errors, heights = [], []
        with path.open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if float(row["time_s"]) == t:
                    h = float(row["depth_m"])
                    q = (float(row["x_m"]) - 4) / (math.sqrt(9.81) * t)
                    exact = min(1, max(0, (2-q)/3)) ** 2
                    errors.append(abs(exact - h))
                    heights.append(h)
    count = n * (n // 2)
    if len(errors) != count or not all(math.isfinite(v) and v >= 0 for v in heights):
        raise ValueError("missing or invalid flood data")
    drift = abs(math.fsum(heights)*50/count - 20)
    report.update(grid=n, mean_error_m=statistics.mean(errors), volume_error_m3=drift)
    if drift > 1e-10 or report["mean_error_m"] > 0.025:
        raise ValueError(report)
    return report


def exchange(binary, repeats):
    args = [binary, "run", ROOT/"examples/equations/exchange_2d.phys",
            "--backend", "cpu", "--grid", "32", "--json"]
    def solve():
        start = time.perf_counter()
        result = json.loads(subprocess.check_output(args))
        elapsed = time.perf_counter() - start
        fields = result["fields"]
        # In the periodic mean both transport terms vanish. The difference
        # decays as exp(-2t) with an initial mean of 1.
        error = abs(fields["b"]["mean_si"] - (1 - math.exp(-1))/2)
        drift = abs(math.fsum(f["integral_si"] for f in fields.values()) - 1)
        if not (error < 4e-6 and drift < 1e-12):
            raise ValueError((error, drift))
        return elapsed, error, drift
    _, error, drift = solve()
    report = measured(lambda: solve()[0], repeats)
    report.update(mean_error_mol_m3=error, mass_error_mol=drift)
    return report


def scene(mj, case, n):
    layers = 4 if case == "stack" else 1
    steps = 96 if case == "fall" else 480
    dt = 1/240
    parts = [f'<mujoco><option timestep="{dt}" gravity="0 0 -9.81"/>',
             '<default><geom condim="1"/></default><worldbody>']
    heights = []
    for i in range(n):
        j = i//layers
        z = 0.1 + 0.2*(i % layers)
        heights.append(z if case != "fall" else 1.5-0.5*9.81*(steps*dt)**2)
        start = z if case == "stack" else 1.5
        parts.append(f'<body pos="{(j%16)*0.5} {(j//16)*0.5} {start}"><freejoint/>'
                     '<geom type="sphere" size="0.1" mass="1"/></body>')
    if case != "fall":
        parts.append('<geom type="plane" size="0 0 0.1"/>')
    model = mj.MjModel.from_xml_string("".join(parts)+"</worldbody></mujoco>")
    data = mj.MjData(model)
    velocity = -9.81*steps*dt if case == "fall" else 0.

    def run():
        mj.mj_resetData(model, data)
        start = time.perf_counter()
        mj.mj_step(model, data, nstep=steps)
        elapsed = time.perf_counter()-start
        if abs(data.time-steps*dt) > 1e-10:
            raise ValueError("MuJoCo step count mismatch")
        return [elapsed, float(abs(data.qpos[2::7]-heights).max()),
                float(abs(data.qvel[2::6]-velocity).max())]
    return steps, run


def compare(mj, binary, case, n, repeats):
    steps, run = scene(mj, case, n)
    def physis():
        return list(map(float, subprocess.check_output([binary, case, str(n)]).split()))
    trials = {"physis": physis, "mujoco": run}
    stats = {k: [] for k in trials}
    for i in range(repeats+1):
        for name in (reversed(trials) if i%2 else trials):
            data = trials[name]()
            if len(data) != 3 or not all(math.isfinite(v) and v >= 0 for v in data):
                raise ValueError("invalid trial")
            if i:
                stats[name].append(data)
    record = dict(case=case, spheres=n, steps=steps, dt_s=1/240)
    for key, values in stats.items():
        times, position, velocity = zip(*values)
        record[key] = dict(median_ms_step=statistics.median(times)*1000/steps,
                           max_height_error_m=max(position), max_velocity_error_m_s=max(velocity))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, default=ROOT/"target/release")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--mujoco", action="store_true")
    p.add_argument("--spheres", type=int, default=64)
    args = p.parse_args()
    if args.repeats < 1 or not 1 <= args.spheres <= 2048:
        p.error("need at least one repeat and 1..2048 spheres")
    binary = args.target/"physis"
    result = dict(host=platform.platform(), repeats=args.repeats,
                  exchange=exchange(binary, args.repeats),
                  flood=[flood(binary, n, args.repeats) for n in (40, 80, 160)])
    if not all(b["mean_error_m"] < a["mean_error_m"] for a, b in zip(result["flood"], result["flood"][1:])):
        raise ValueError("water-depth error did not decrease on refinement")
    if args.mujoco:
        os.environ.setdefault("MUJOCO_GL", "disable")
        import mujoco
        result["mujoco_version"] = mujoco.__version__
        result["rigid"] = [compare(mujoco, args.target/"examples/rigid_reference", case,
                                   args.spheres, args.repeats)
                           for case in ("fall", "land", "stack")]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
