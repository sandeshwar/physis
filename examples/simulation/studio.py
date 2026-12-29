"""Local 3D scene editor for Physis. Python 3.9+, no packages required.

Scenes are edited with add_body()/remove_body()/move_body()/
set_velocity() (POST /edit/add, /edit/remove, /edit/move and
/edit/velocity), persisted with load_scene()/save_scene(), and
exported to video with export_video() (POST /edit/export-video or
studio.py --export-video out.mp4 --frames-dir DIR), which needs
an ffmpeg executable on PATH.
"""
import argparse
import base64
import binascii
import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import re
import shutil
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


SUPPORTED_KINDS = ("sphere", "box")


def _finite_number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}")
    return value


def _finite_vector(value, name, low, high):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a list of three numbers")
    return [_finite_number(item, name, low, high) for item in value]


def _scene_bodies(scene):
    if not isinstance(scene, dict):
        raise ValueError("Scene must be an object with a 'bodies' list")
    bodies = scene.get("bodies")
    if not isinstance(bodies, list):
        raise ValueError("Scene must have a 'bodies' list")
    for body in bodies:
        if not isinstance(body, dict):
            raise ValueError("Each body in a scene must be an object")
    return bodies


def _ensure_ids(scene):
    """Give every body a stable integer id and remember the next free id.

    Legacy scenes have no per-body id (the insertion index was the
    id). Materialising ids in insertion order preserves those ids
    and then keeps them stable across removals, while
    scene['next_id'] makes sure an id is never reused after its
    body is deleted. Existing consumers (command(), the web UI)
    ignore the extra keys.
    """
    bodies = _scene_bodies(scene)
    seen = set()
    highest = -1
    for body in bodies:
        body_id = body.get("id")
        if type(body_id) is int:
            if body_id < 0:
                raise ValueError(f"Body id must be a non-negative integer, got {body_id}")
            if body_id in seen:
                raise ValueError(f"Duplicate body id: {body_id}")
            seen.add(body_id)
            highest = max(highest, body_id)
    stored = scene.get("next_id")
    next_id = max(stored if type(stored) is int else 0, highest + 1)
    for body in bodies:
        if type(body.get("id")) is not int:
            body["id"] = next_id
            next_id += 1
    scene["next_id"] = next_id
    return scene


def _find_body(scene, body_id):
    if type(body_id) is not int:
        raise ValueError(f"Unknown body id: {body_id!r}")
    for index, body in enumerate(scene["bodies"]):
        if body.get("id") == body_id:
            data = body.get("data")
            if not isinstance(data, list) or len(data) != 8:
                raise ValueError(f"Body {body_id} has invalid data: expected [x, y, z, size, mass, vx, vy, vz]")
            return index, body
    raise ValueError(f"Unknown body id: {body_id}")


def add_body(scene, kind, position, velocity=None, radius=None, size=None, mass=1.0):
    """Return a copy of scene with a new body appended.

    kind must be "sphere" or "box" (the kinds command() and the UI
    support; rods/links are not bodies). position is [x, y, z] in
    metres and velocity is [vx, vy, vz] in m/s (default zero). Pass
    the radius (half size for a box) as radius or size (default
    0.2) and mass in kg (default 1). The new body gets a stable id
    in body["id"] and scene["next_id"] is advanced so ids are
    never reused. The input scene is not modified.
    """
    if kind not in SUPPORTED_KINDS:
        raise ValueError(f"Unknown body kind {kind!r}: supported kinds are 'sphere' and 'box'")
    if radius is not None and size is not None and radius != size:
        raise ValueError("Pass only one of radius and size, or pass the same value for both")
    chosen = radius if radius is not None else size
    if chosen is None:
        chosen = 0.2
    size_value = _finite_number(chosen, "radius/size", 0.05, 2)
    position = _finite_vector(position, "position", -10, 10)
    velocity = [0, 0, 0] if velocity is None else _finite_vector(velocity, "velocity", -20, 20)
    mass = _finite_number(mass, "mass", 0, 100)
    if mass == 0 and any(velocity):
        raise ValueError("A fixed object (mass 0) needs zero velocity")
    new_scene = copy.deepcopy(scene)
    bodies = _scene_bodies(new_scene)
    if len(bodies) >= 24:
        raise ValueError("Scene already has the maximum of 24 bodies")
    _ensure_ids(new_scene)
    bodies.append({"id": new_scene["next_id"], "kind": kind,
                   "data": [*position, size_value, mass, *velocity]})
    new_scene["next_id"] += 1
    return new_scene


def remove_body(scene, body_id):
    """Return a copy of scene without the body with id body_id.

    Rods attached to the removed body are dropped and the indices
    of the remaining links are remapped to the new insertion
    order. The input scene is not modified.
    """
    new_scene = copy.deepcopy(scene)
    bodies = _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    index, _body = _find_body(new_scene, body_id)
    if len(bodies) <= 1:
        raise ValueError("Scene must keep at least one body")
    del bodies[index]
    if "links" in new_scene:
        links = new_scene["links"]
        if not isinstance(links, list):
            raise ValueError("Scene links must be a list")
        remapped = []
        for link in links:
            try:
                a, b, limit = link
            except (TypeError, ValueError):
                raise ValueError(f"Invalid link in scene: {link!r}")
            if a == index or b == index:
                continue
            if type(a) is not int or type(b) is not int or not 0 <= a <= len(bodies) or not 0 <= b <= len(bodies):
                raise ValueError(f"Link in scene references an unknown body: {link!r}")
            remapped.append([a - 1 if a > index else a, b - 1 if b > index else b, limit])
        new_scene["links"] = remapped
    return new_scene


def move_body(scene, body_id, position):
    """Return a copy of scene with body body_id moved to position [x, y, z]."""
    position = _finite_vector(position, "position", -10, 10)
    new_scene = copy.deepcopy(scene)
    _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    _index, body = _find_body(new_scene, body_id)
    body["data"][0:3] = position
    return new_scene


def set_velocity(scene, body_id, velocity):
    """Return a copy of scene with body body_id's velocity set to [vx, vy, vz]."""
    velocity = _finite_vector(velocity, "velocity", -20, 20)
    new_scene = copy.deepcopy(scene)
    _scene_bodies(new_scene)
    _ensure_ids(new_scene)
    _index, body = _find_body(new_scene, body_id)
    if body["data"][4] == 0 and any(velocity):
        raise ValueError("A fixed object (mass 0) needs zero velocity")
    body["data"][5:8] = velocity
    return new_scene


def _validate_scene(scene):
    bodies = _scene_bodies(scene)
    if not 1 <= len(bodies) <= 24:
        raise ValueError("Scene must contain from 1 to 24 bodies")
    ranges = [(-10, 10), (-10, 10), (-10, 10), (0.05, 2),
              (0, 100), (-20, 20), (-20, 20), (-20, 20)]
    for i, body in enumerate(bodies):
        if body.get("kind") not in SUPPORTED_KINDS:
            raise ValueError(f"Body {i} has unknown kind {body.get('kind')!r}: supported kinds are 'sphere' and 'box'")
        data = body.get("data")
        if not isinstance(data, list) or len(data) != 8:
            raise ValueError(f"Body {i} data must be [x, y, z, size, mass, vx, vy, vz]")
        for j, (value, (low, high)) in enumerate(zip(data, ranges)):
            _finite_number(value, f"Body {i} data[{j}]", low, high)
        if data[4] == 0 and any(data[5:]):
            raise ValueError(f"Body {i} is fixed (mass 0) but has a non-zero velocity")
    links = scene.get("links", [])
    if not isinstance(links, list) or len(links) > 48:
        raise ValueError("Scene links must be a list of at most 48 links")
    for link in links:
        try:
            a, b, limit = link
        except (TypeError, ValueError):
            raise ValueError(f"Invalid link in scene: {link!r}")
        if type(a) is not int or type(b) is not int or not 0 <= a < len(bodies) or not 0 <= b < len(bodies) or a == b:
            raise ValueError(f"Invalid link in scene: {link!r}")
        _finite_number(limit, "link limit", 0, 1e5)


def load_scene(path):
    """Read a scene JSON file written by save_scene() and return the scene."""
    scene = json.loads(Path(path).read_text(encoding="utf8"))
    _validate_scene(scene)
    return scene


def save_scene(scene, path):
    """Validate scene and write it as JSON to path. Returns the path."""
    _validate_scene(scene)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return dest


def apply_edit(path, payload):
    """Apply one /edit/* request body to its scene and return the reply dict.

    The payload is {"scene": ..., ...} as sent by the web UI; the
    reply is {"scene": updated_scene} plus an "id" for a newly
    added body.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    scene = payload.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("Request must include a 'scene' object")
    body_id = payload["body_id"] if "body_id" in payload else payload.get("id")
    if path == "/edit/add":
        new_scene = add_body(scene, payload.get("kind"), payload.get("position"),
                             velocity=payload.get("velocity"), radius=payload.get("radius"),
                             size=payload.get("size"), mass=payload.get("mass", 1.0))
        return {"scene": new_scene, "id": new_scene["bodies"][-1]["id"]}
    if path == "/edit/remove":
        return {"scene": remove_body(scene, body_id)}
    if path == "/edit/move":
        return {"scene": move_body(scene, body_id, payload.get("position"))}
    if path == "/edit/velocity":
        return {"scene": set_velocity(scene, body_id, payload.get("velocity"))}
    raise ValueError(f"Unknown edit path: {path}")


def _decode_png_frame(value, index):
    if not isinstance(value, str) or not value.startswith("data:image/png;base64,"):
        raise ValueError(f"Frame {index} must be a PNG data URL")
    try:
        raw = base64.b64decode(value.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"Frame {index} is not valid base64: {error}") from error
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Frame {index} is not a PNG image")
    return raw


def export_video(frames_dir, out_path, fps=12):
    """Encode the PNG frames in frames_dir as an H.264 mp4 at out_path.

    Frames are the PNG files in the directory, in filename order;
    frame_0000.png, frame_0001.png, ... is the naming the studio
    video endpoint writes. Raises RuntimeError when ffmpeg is not
    on PATH or encoding fails (never a fake success), and
    ValueError for a missing/empty frames directory or bad fps.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH: install ffmpeg to export video")
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 240:
        raise ValueError("fps must be a finite number greater than 0 and at most 240")
    source = Path(frames_dir)
    if not source.is_dir():
        raise ValueError(f"Frames directory does not exist or is not a directory: {frames_dir}")
    frames = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not frames:
        raise ValueError(f"No PNG frames found in {source}: expected files such as frame_0000.png, frame_0001.png, ...")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fps_text = "%g" % fps
    with tempfile.TemporaryDirectory() as work:
        matches = [re.fullmatch(r"frame_(\d+)\.png", frame.name) for frame in frames]
        numbers = [int(m.group(1)) for m in matches] if all(matches) else []
        widths = {len(m.group(1)) for m in matches} if all(matches) else set()
        if numbers and len(widths) == 1 and numbers == sorted(numbers) and numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            width = widths.pop()
            input_args = ["-framerate", fps_text, "-start_number", str(numbers[0]),
                          "-i", str(source / f"frame_%0{width}d.png")]
        else:
            listing = Path(work) / "frames.txt"
            duration_text = "%g" % (1.0 / fps)
            lines = []
            for frame in frames:
                escaped = str(frame.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append(f"duration {duration_text}")
            last = str(frames[-1].resolve()).replace("'", "'\\''")
            lines.append(f"file '{last}'")
            listing.write_text("\n".join(lines) + "\n", encoding="utf8")
            input_args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        args = [ffmpeg, "-y", *input_args, "-r", fps_text, "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
        result = subprocess.run(args, capture_output=True, text=True)
        if result.returncode:
            detail = (result.stderr or result.stdout or "").strip()
            suffix = f": {detail[-1000:]}" if detail else ""
            raise RuntimeError(f"ffmpeg failed to encode video{suffix}")
    if not dest.is_file() or not dest.stat().st_size:
        raise RuntimeError(f"ffmpeg did not create a video at {dest}")
    return dest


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

    def respond_bytes(self, data, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.respond(self.server.html, "text/html")

    def do_POST(self):
        edit_paths = ("/edit/add", "/edit/remove", "/edit/move", "/edit/velocity",
                      "/edit/export-video")
        if (self.path != "/run" and self.path not in edit_paths
                or self.headers.get("Origin") != self.server.origin
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            limit = 134217728 if self.path == "/edit/export-video" else 16384
            if not 0 < size <= limit:
                return self.send_error(413)
            payload = json.loads(self.rfile.read(size))
            if self.path == "/run":
                stats = {}
                result = simulate(self.server.binary, payload, stats)
                return self.respond(result, "text/csv", stats=stats)
            if self.path == "/edit/export-video":
                return self._export_video_response(payload)
            return self.respond(json.dumps(apply_edit(self.path, payload)), "application/json")
        except RuntimeError as error:
            return self.respond(str(error), "text/plain", 500)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError,
                subprocess.TimeoutExpired) as error:
            return self.respond(str(error), "text/plain", 400)

    def _export_video_response(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        frames = payload.get("frames")
        if not isinstance(frames, list) or not frames or len(frames) > 1000:
            raise ValueError("Request must include from 1 to 1000 PNG frames")
        with tempfile.TemporaryDirectory() as work:
            frames_dir = Path(work) / "frames"
            frames_dir.mkdir()
            for index, frame in enumerate(frames):
                (frames_dir / f"frame_{index:04d}.png").write_bytes(
                    _decode_png_frame(frame, index))
            video = export_video(frames_dir, Path(work) / "studio.mp4",
                                 payload.get("fps", 12))
            data = video.read_bytes()
        return self.respond_bytes(data, "video/mp4", filename="studio.mp4")
        self.respond(result, "text/csv", stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/physis"))
    parser.add_argument("--offline", type=Path, help="save an editor with a replay from Physis")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export-video", type=Path, metavar="MP4",
                        help="encode PNG frames in --frames-dir as an mp4 and exit")
    parser.add_argument("--frames-dir", type=Path,
                        help="directory of frame_0000.png, ... frames for --export-video")
    parser.add_argument("--video-fps", type=float, default=12,
                        help="frames per second for --export-video (default 12)")
    args = parser.parse_args()
    if args.export_video is not None:
        if args.frames_dir is None:
            parser.error("--export-video requires --frames-dir")
        print(export_video(args.frames_dir, args.export_video, args.video_fps), flush=True)
        return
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
