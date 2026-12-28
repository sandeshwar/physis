"""Local 3D scene editor for Physis. Python 3.9+, no packages required."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import re
import subprocess
from time import perf_counter
import tempfile

HERE = Path(__file__).resolve().parent


def number(x, low, high):
    if type(x) not in (int, float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError(f"Expected a number from {low} to {high}")
    return str(x)


def command(binary, scene):
    """Accept only numeric scene settings. The caller never supplies a path."""
    objects = scene["bodies"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= 24:
        raise ValueError("Select 1 to 24 bodies")
    args = [str(binary), "simulate", "collide", "--floor=0", "--frames=180",
            "--duration=" + number(scene["duration"], 0.1, 10),
            "--friction=" + number(scene.get("friction", 0.3), 0, 5),
            "--gravity=" + number(scene["gravity"], 0, 40),
            "--restitution=" + number(scene["bounce"], 0, 1)]
    for b in objects:
        x, y, z, size, mass, u, v, w = b["data"]
        p = [number(q, -10, 10) for q in (x, y, z)]
        velocity = [number(q, -20, 20) for q in (u, v, w)]
        radius = number(size, 0.05, 2)
        m = number(mass, 0, 100)
        if mass == 0 and any((u, v, w)):
            raise ValueError("A fixed object needs zero velocity")
        if b["kind"] not in ("box", "sphere"):
            raise ValueError("Unknown shape")
        half = [radius] * (3 if b["kind"] == "box" else 1)
        args.append("--" + b["kind"] + "=" + ",".join(p + half + [m] + velocity))
    # UI indices follow insertion order. The solver always places spheres
    # before boxes, preserving insertion order within each shape.
    order = sorted(range(len(objects)), key=lambda k: objects[k]["kind"] == "box")
    links = scene.get("links", [])
    if not isinstance(links, list) or len(links) > 48:
        raise ValueError("Use at most 48 links")
    seen = set()
    for link in links:
        a, b, limit = link
        if any(type(i) is not int or not 0 <= i < len(objects) for i in (a, b)) or a == b:
            raise ValueError("A rod must connect two different objects")
        pair = tuple(sorted((a, b)))
        if pair in seen:
            raise ValueError("Duplicate rod")
        seen.add(pair)
        length = math.dist(objects[a]["data"][:3], objects[b]["data"][:3])
        args.append("--link=" + ",".join((str(order.index(a)), str(order.index(b)),
                                         number(length, 1e-8, 40), number(limit, 0, 1e5))))
    return args


def simulate(binary, scene, stats=None):
    args = command(binary, scene)
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / "results.csv"
        start = perf_counter()
        result = subprocess.run([*args, "--csv", str(dest)], capture_output=True,
                                text=True, timeout=10, cwd=work)
        if result.returncode:
            raise ValueError(result.stderr[:512])
        if stats is not None:
            stats["wall_ms"] = round((perf_counter() - start) * 1000, 3)
            contacts = re.search(r"(\d+) contact samples", result.stdout)
            stats["contacts"] = int(contacts.group(1)) if contacts else None
            events = re.findall(r"^link (\d+) broken by frame (\d+)$", result.stdout, re.M)
            stats["breaks"] = {int(k): int(f) for k, f in events}
        return dest.read_text(encoding="utf8")


class Studio(BaseHTTPRequestHandler):
    def respond(self, content, mime, status=200, stats=None):
        data = content.encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if stats is not None:
            self.send_header("X-Physis-Stats", json.dumps(stats))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.respond(self.server.html, "text/html")

    def do_POST(self):
        if (self.path != "/run" or self.headers.get("Origin") != self.server.origin
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16384:
                return self.send_error(413)
            stats = {}
            result = simulate(self.server.binary, json.loads(self.rfile.read(size)), stats)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError,
                subprocess.TimeoutExpired) as error:
            return self.respond(str(error), "text/plain", 400)
        self.respond(result, "text/csv", stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/physis"))
    parser.add_argument("--offline", type=Path, help="save an editor with a replay from Physis")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    html = (HERE / "studio.html").read_text(encoding="utf8")
    scene = json.loads(html.split('id="initial">')[1].split("</script>")[0])
    stats = {}
    samples = simulate(binary, scene, stats)
    html = html.replace("/*SAMPLES*/null", json.dumps(samples))
    html = html.replace("/*STATS*/null", json.dumps(stats))
    if args.offline:
        with args.offline.open("x", encoding="utf8") as out:
            out.write(html.replace("/*OFFLINE*/false", "true"))
        return
    with HTTPServer(("127.0.0.1", args.port), Studio) as server:
        server.origin = f"http://127.0.0.1:{server.server_port}"
        server.binary = binary
        server.html = html
        print(server.origin, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
