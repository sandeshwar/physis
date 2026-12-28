"""Compare automatic and explicit integration on the same heat exchange law.

Use --baseline to time an older CLI on the explicit input. Report the
median of interleaved runs. Wall times vary by machine and CPU load.
"""
import argparse
import json
from math import cos, exp, hypot, pi
from pathlib import Path
import statistics
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "examples/equations/stiff_exchange.phys"


def run(binary, file, n):
    report = json.loads(subprocess.check_output(
        [binary, "run", file, "--backend", "cpu", "--grid", str(n), "--json"]))
    hot = report["fields"]["hot"]
    cold = report["fields"]["cold"]
    if abs(hot["mean_si"] + cold["mean_si"] - 600) > 1e-8:
        raise ValueError("heat budget changed")
    # Fourier mode decays with the exponential of the two-field matrix.
    # Its diagonal entries are -1-k² and -1-0.1k² and off-diagonals 1.
    k2 = (2*pi)**2
    mid = -1 - 0.55*k2
    gap = hypot(0.45*k2, 1)
    high, low = (exp((mid + d)*0.25) for d in [gap, -gap])
    a, b = (high+low)/2, (high-low)/(2*gap)
    errors = []
    for field, sign, amp in [(hot, 1, a-0.45*k2*b), (cold, -1, b)]:
        mean = 300 + sign*10*exp(-0.5)
        errors.append(abs(mean-field["mean_si"]))
        errors.append(abs(mean+5*amp*cos(pi/n)-field["max_si"]))
    return report["steps"], report["elapsed_seconds"], max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/physis")
    parser.add_argument("--baseline")
    parser.add_argument("--grid", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.grid < 4 or args.repeats < 1:
        parser.error("grid >= 4 and repeats >= 1 required")
    with tempfile.TemporaryDirectory() as directory:
        explicit = Path(directory) / "explicit.phys"
        explicit.write_text(SOURCE.read_text(encoding="utf8").replace("    integrator : auto\n", ""), encoding="utf8")
        cases = {"explicit": (args.binary, explicit), "auto": (args.binary, SOURCE)}
        if args.baseline:
            cases["baseline"] = (args.baseline, explicit)
        runs = {name: [] for name in cases}
        for i in range(args.repeats):
            for name in (reversed(cases) if i % 2 else cases):
                runs[name].append(run(*cases[name], args.grid))
        print("method,steps,median_seconds,max_mean_or_peak_error_K")
        for name, values in runs.items():
            steps, times, errors = zip(*values)
            print(f"{name},{steps[0]},{statistics.median(times):.7f},{max(errors):.6g}")


if __name__ == "__main__":
    main()
