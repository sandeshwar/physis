#!/usr/bin/env python3
"""Offline tests for the Physis cinematic WebGL2 viewer.

Run from anywhere:

    python3 examples/simulation/test_cinematic.py
    python3 examples/simulation/test_cinematic.py --screenshots /tmp/physis-cinematic-shots --full

The test builds a small smoke HTML with examples/simulation/cinematic.py (all
four scenes, tiny grids/frames), checks the packed data contract, shader and
HTML structure, runs node --check on the embedded renderer, and drives
headless Chrome (fresh user-data-dir per run, SwiftShader WebGL2) to confirm
every scene reaches the ready state and produces non-blank screenshots.

With --full it also builds the default full gallery and captures 1440x900
screenshots of every scene and volume mode. Screenshots are verified with a
small pure-stdlib PNG decoder (luma variance, unique colours, central region
variance, and distinctness between scenes/modes). All browser work needs no
external Python packages. Chrome/Chromium is optional: when it is not found
the browser checks are skipped cleanly and the process still exits 0 when the
structural checks pass.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CINEMATIC = HERE / "cinematic.py"
RENDERER = HERE / "renderer.js"
TEMPLATE = HERE / "cinematic.html.in"

SMOKE_SCENES = ("rigid", "splash", "gas", "weather")
GAS_MODES = ("fire", "schlieren", "pressure")
WEATHER_MODES = ("combined", "cloud", "rain", "smoke")

SMOKE_BUILD_ARGS = [
    "--collide-frames", "14",
    "--splash-frames", "5",
    "--blast-grid", "8", "--blast-frames", "3",
    "--weather-grid", "6", "--weather-frames", "4", "--weather-duration", "24",
]

SMOKE_SHOTS = [
    ("smoke_rigid", 1280, 800, "scene=rigid&t=0.95&play=0&quality=medium"),
    ("smoke_splash", 1280, 800, "scene=splash&t=0.24&play=0&quality=medium"),
    ("smoke_gas_fire", 1280, 800, "scene=gas&t=0.000225&play=0&quality=medium&mode=fire"),
    ("smoke_gas_schlieren", 1280, 800, "scene=gas&t=0.00045&play=0&quality=medium&mode=schlieren"),
    ("smoke_weather", 1280, 800, "scene=weather&t=20&play=0&quality=medium&mode=combined"),
]

FULL_SHOTS = [
    ("rigid", 1440, 900, "scene=rigid&t=0.95&play=0&quality=medium"),
    ("splash", 1440, 900, "scene=splash&t=0.31&play=0&quality=medium"),
    ("gas_fire", 1440, 900, "scene=gas&t=0.000225&play=0&quality=medium&mode=fire"),
    ("gas_schlieren", 1440, 900, "scene=gas&t=0.00045&play=0&quality=medium&mode=schlieren"),
    ("gas_pressure", 1440, 900, "scene=gas&t=0.00045&play=0&quality=medium&mode=pressure"),
    ("weather_combined", 1440, 900, "scene=weather&t=120&play=0&quality=medium&mode=combined"),
    ("weather_cloud", 1440, 900, "scene=weather&t=120&play=0&quality=medium&mode=cloud"),
    ("weather_rain", 1440, 900, "scene=weather&t=120&play=0&quality=medium&mode=rain"),
    ("weather_smoke", 1440, 900, "scene=weather&t=120&play=0&quality=medium&mode=smoke"),
]


class Report:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures = []

    def ok(self, condition, label, detail=""):
        if condition:
            self.passed += 1
            print("PASS  " + label)
        else:
            self.failed += 1
            self.failures.append(label + (": " + detail if detail else ""))
            print("FAIL  " + label + ((" — " + detail) if detail else ""))
        return bool(condition)

    def skip(self, label, detail=""):
        self.skipped += 1
        print("SKIP  " + label + ((" — " + detail) if detail else ""))


# --------------------------------------------------------------------- PNG --
def read_png(path):
    """Minimal 8-bit RGB/RGBA non-interlaced PNG decoder (stdlib only)."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file: " + str(path))
    pos = 8
    width = height = color_type = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if depth != 8 or interlace != 0 or color_type not in (2, 6):
                raise ValueError("unsupported PNG format (depth " + str(depth) + ", type " + str(color_type) + ")")
        elif kind == b"IDAT":
            idat.extend(chunk)
        elif kind == b"IEND":
            break
    if width is None:
        raise ValueError("PNG has no IHDR")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    rows = []
    prev = bytearray(stride)
    off = 0
    for _y in range(height):
        filt = raw[off]
        off += 1
        line = bytearray(raw[off:off + stride])
        off += stride
        if filt == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 255
        elif filt == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif filt == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif filt == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        elif filt != 0:
            raise ValueError("bad PNG filter " + str(filt))
        rows.append(line)
        prev = line
    return width, height, channels, rows


def png_stats(path, step=2):
    """Luma variance, unique-colour count, central-region variance, mean RGB."""
    width, height, channels, rows = read_png(path)
    n = 0
    luma_sum = luma_sq = 0.0
    center_sum = center_sq = 0.0
    center_n = 0
    mean = [0.0, 0.0, 0.0]
    unique = set()
    bx_count, by_count = 16, 9
    block_sum = [[[0.0, 0.0, 0.0, 0] for _ in range(bx_count)] for _ in range(by_count)]
    for y in range(0, height, step):
        row = rows[y]
        in_center_y = 0.22 * height <= y <= 0.82 * height
        by = min(by_count - 1, y * by_count // height)
        for x in range(0, width, step):
            o = x * channels
            r = row[o]
            g = row[o + 1]
            b = row[o + 2]
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            luma_sum += lum
            luma_sq += lum * lum
            mean[0] += r
            mean[1] += g
            mean[2] += b
            unique.add(((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4))
            bx = min(bx_count - 1, x * bx_count // width)
            cell = block_sum[by][bx]
            cell[0] += r
            cell[1] += g
            cell[2] += b
            cell[3] += 1
            n += 1
            if in_center_y and 0.26 * width <= x <= 0.74 * width:
                center_sum += lum
                center_sq += lum * lum
                center_n += 1
    luma_mean = luma_sum / max(1, n)
    luma_std = math.sqrt(max(0.0, luma_sq / max(1, n) - luma_mean * luma_mean))
    center_mean = center_sum / max(1, center_n)
    center_std = math.sqrt(max(0.0, center_sq / max(1, center_n) - center_mean * center_mean))
    return {
        "width": width, "height": height, "channels": channels,
        "luma_mean": round(luma_mean, 3), "luma_std": round(luma_std, 3),
        "center_mean": round(center_mean, 3), "center_std": round(center_std, 3),
        "unique_colors": len(unique),
        "mean_rgb": [round(c / max(1, n), 2) for c in mean],
        "blocks": [[[round(cell[0] / cell[3], 2), round(cell[1] / cell[3], 2), round(cell[2] / cell[3], 2)]
                    for cell in row] for row in block_sum],
    }


def block_distance(a, b):
    """Mean Euclidean RGB distance across a 16x9 block grid of two screenshots."""
    total = 0.0
    for row_a, row_b in zip(a["blocks"], b["blocks"]):
        for cell_a, cell_b in zip(row_a, row_b):
            total += math.sqrt(sum((cell_a[i] - cell_b[i]) ** 2 for i in range(3)))
    return total / (len(a["blocks"]) * len(a["blocks"][0]))


def check_screenshot(rep, path, label, expect_min_width=1000, expect_min_height=600):
    path = Path(path)
    if not rep.ok(path.is_file() and path.stat().st_size > 8000, label + " file written",
                  "size=" + str(path.stat().st_size if path.exists() else 0)):
        return None
    try:
        stats = png_stats(path)
    except Exception as exc:  # noqa: BLE001 - report and continue
        rep.ok(False, label + " PNG decodes", str(exc))
        return None
    rep.ok(stats["width"] >= expect_min_width and stats["height"] >= expect_min_height,
           label + " size " + str(stats["width"]) + "x" + str(stats["height"]),
           "expected at least " + str(expect_min_width) + "x" + str(expect_min_height))
    rep.ok(stats["unique_colors"] >= 40, label + " not blank (unique colours " + str(stats["unique_colors"]) + ")",
           "too few colours")
    rep.ok(stats["luma_std"] >= 6.0, label + " image contrast (luma std " + str(stats["luma_std"]) + ")",
           "flat image")
    rep.ok(stats["center_std"] >= 3.5 and stats["center_mean"] >= 2.0,
           label + " scene content in central region",
           "center mean=" + str(stats["center_mean"]) + " std=" + str(stats["center_std"]))
    print("      stats " + label + ": " + json.dumps(stats, separators=(",", ":")))
    return stats


# ------------------------------------------------------------------ Chrome --
def find_chrome(explicit=None):
    candidates = []
    if explicit:
        candidates.append(explicit)
    for key in ("CHROME", "CHROME_PATH", "GOOGLE_CHROME", "CHROMIUM"):
        value = os.environ.get(key)
        if value:
            candidates.append(value)
    candidates += [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium",
        "/usr/bin/chromium-browser", "/snap/bin/chromium",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    ]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def chrome_common(chrome, user_dir, width, height, budget):
    return [
        chrome, "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
        "--hide-scrollbars", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
        "--ignore-gpu-blocklist", "--disable-dev-shm-usage",
        "--user-data-dir=" + str(user_dir),
        "--window-size=" + str(width) + "," + str(height),
        "--virtual-time-budget=" + str(budget),
    ]


def chrome_dom_state(chrome, html_url, temp_root, timeout=150):
    """Return parsed diag attributes and the DOM text, or (None, stderr)."""
    user_dir = Path(tempfile.mkdtemp(prefix="cine-dom-", dir=str(temp_root)))
    cmd = chrome_common(chrome, user_dir, 1000, 700, 9000) + ["--dump-dom", html_url]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
    except subprocess.TimeoutExpired:
        return None, "chrome dump-dom timed out"
    dom = proc.stdout or ""
    match = re.search(r'<div id="diag"[^>]*>', dom)
    attrs = {}
    if match:
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', match.group(0)))
    detail = (proc.stderr or "")
    return (attrs if attrs else None), detail[-600:]


def chrome_screenshot(chrome, html_url, out_path, width, height, budget, temp_root, timeout=240):
    user_dir = Path(tempfile.mkdtemp(prefix="cine-shot-", dir=str(temp_root)))
    cmd = chrome_common(chrome, user_dir, width, height, budget) + [
        "--screenshot=" + str(out_path), html_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
    except subprocess.TimeoutExpired:
        return False, "chrome screenshot timed out"
    return (proc.returncode == 0 and Path(out_path).is_file()), (proc.stderr or "")[-500:]


def check_diag(rep, attrs, expected_scene, label, detail=""):
    if attrs is None:
        rep.ok(False, label, "no diagnostic state found " + detail)
        return
    state = attrs.get("data-state")
    scene = attrs.get("data-scene")
    webgl = attrs.get("data-webgl")
    err = attrs.get("data-error", "")
    rep.ok(state == "ready" and webgl == "2" and scene == expected_scene,
           label,
           "state=" + str(state) + " webgl=" + str(webgl) + " scene=" + str(scene) + " error=" + err[:240]
           + ((" " + detail) if detail else ""))


# ------------------------------------------------------------- structural --
def decode_buffer(blob):
    raw = base64.b64decode(blob["data"])
    return raw


def check_shape_count(rep, scene_id, name, blob, expected_shape):
    shape = blob.get("shape")
    count = 1
    for value in shape or []:
        count *= value
    total = count
    encoding = blob.get("encoding")
    bytes_per = {"f32le": 4, "u16le": 2, "u8le": 1}.get(encoding, 0)
    raw = decode_buffer(blob)
    rep.ok(shape == list(expected_shape) and blob.get("count") == total and len(raw) == total * bytes_per,
           scene_id + " buffer " + name + " shape/count",
           "shape=" + repr(shape) + " count=" + str(blob.get("count")) + " bytes=" + str(len(raw)))
    return raw


def check_smoke_payload(rep, payload):
    rep.ok(payload.get("format") == "physis-cinematic/1", "payload format version")
    scenes = payload.get("scenes") or []
    rep.ok([s.get("id") for s in scenes] == list(SMOKE_SCENES), "payload has all four scenes in order")
    by_id = {s["id"]: s for s in scenes}

    # rigid
    sc = by_id.get("rigid") or {}
    d = sc.get("rigid") or {}
    times = sc.get("times") or []
    bodies = d.get("bodies") or []
    rep.ok(len(times) == 15 and d.get("frames") == 14, "rigid: 14 frames -> 15 time samples (from CSV)",
           "times=" + str(len(times)))
    rep.ok(all(times[i] < times[i + 1] for i in range(len(times) - 1)) and abs(times[-1] - 2.0) < 1e-6,
           "rigid: strictly increasing times ending at 2.0 s")
    rep.ok(len(bodies) == 6 and sum(1 for b in bodies if b.get("fixed")) == 1, "rigid: 5 dynamic bodies + floor")
    buf = (d.get("buffers") or {}).get("transforms") or {}
    check_shape_count(rep, "rigid", "transforms", buf, (15, 6, 3))
    rep.ok((d.get("materials") or [{}])[-1].get("name") == "Studio slate", "rigid: floor material present")
    rep.ok(abs(float(d.get("gravity", 0)) - 9.80665) < 1e-9, "rigid: gravity is 9.80665 m/s^2 (HUD reads it)")

    # splash
    sc = by_id.get("splash") or {}
    d = sc.get("splash") or {}
    times = sc.get("times") or []
    rep.ok(len(times) == 6 and abs(times[-1] - 0.8) < 1e-6, "splash: 5 frames -> 6 CSV samples spanning 0.8 s")
    rep.ok(d.get("count") == 2099, "splash: 2,099 particles")
    check_shape_count(rep, "splash", "positions", (d.get("buffers") or {}).get("positions") or {}, (6, 2099, 3))
    check_shape_count(rep, "splash", "speed", (d.get("buffers") or {}).get("speed") or {}, (6, 2099))
    rep.ok((sc.get("colorbar") or {}).get("label", "").startswith("Particle speed"), "splash: foam colorbar metadata")

    # gas
    sc = by_id.get("gas") or {}
    d = sc.get("gas") or {}
    times = sc.get("times") or []
    rep.ok(len(times) == 4 and d.get("grid") == [8, 8, 8], "gas: 3 frames and 8^3 grid from CLI args")
    rep.ok(abs(times[-1] - 0.0006) < 1e-9, "gas: span 0.6 ms from CSV times")
    raw_a = check_shape_count(rep, "gas", "fieldA", (d.get("buffers") or {}).get("fieldA") or {}, (4, 8, 8, 8, 4))
    raw_b = check_shape_count(rep, "gas", "fieldB", (d.get("buffers") or {}).get("fieldB") or {}, (4, 8, 8, 8, 1))
    if raw_a and raw_b:
        qa = struct.unpack("<%dH" % (len(raw_a) // 2), raw_a)
        qb = struct.unpack("<%dH" % (len(raw_b) // 2), raw_b)
        # temperature is fieldA channel 2
        temps = qa[2::4]
        rep.ok(max(temps) > 30000 and min(temps) == 0, "gas: quantised temperature channel populated")
        rep.ok(max(qb) > 0 and max(qa) >= 65535, "gas: all packed channels normalised to observed data range")
    chans = d.get("channels") or {}
    rep.ok(all(k in chans for k in ("density", "pressure", "temperature", "fuel", "products")),
           "gas: density/pressure/temperature/fuel/products descriptors")
    rep.ok([m.get("id") for m in sc.get("modes") or []] == list(GAS_MODES), "gas: fire/schlieren/pressure modes")
    rep.ok(bool(sc.get("modes") and sc["modes"][2].get("colorbar", {}).get("log")), "gas: pressure colorbar is log-scaled")
    rep.ok((d.get("schliRange") or [0, 0])[1] > 0, "gas: Schlieren gradient range derived from data")

    # weather
    sc = by_id.get("weather") or {}
    d = sc.get("weather") or {}
    times = sc.get("times") or []
    rep.ok(len(times) == 5 and d.get("grid") == [6, 6, 6], "weather: 4 frames and 6^3 grid from smoke override")
    rep.ok(abs(times[-1] - 24.0) < 1e-6, "weather: span 24 s from overridden module times")
    check_shape_count(rep, "weather", "fields", (d.get("buffers") or {}).get("fields") or {}, (5, 6, 6, 6, 3))
    rep.ok([m.get("id") for m in sc.get("modes") or []] == list(WEATHER_MODES),
           "weather: combined/cloud/rain/smoke modes")
    rep.ok(all((m.get("colorbar") or {}).get("max") is not None for m in sc["modes"][1:]),
           "weather: single-field modes carry colour bars")

    # generic camera/env sanity
    for sid in SMOKE_SCENES:
        sc = by_id.get(sid) or {}
        cam = sc.get("camera") or {}
        env = sc.get("env") or {}
        ok = (isinstance(cam.get("distance"), (int, float)) and cam["distance"] > 0
              and isinstance(cam.get("target"), list) and len(cam["target"]) == 3
              and isinstance(env.get("sunDir"), list) and len(env["sunDir"]) == 3
              and isinstance(sc.get("limits"), list) and len(sc["limits"]) >= 2)
        rep.ok(ok, sid + ": camera, environment and limitations metadata")


def check_html_structure(rep, html, smooth=True):
    rep.ok(html.count("__PHYSIS_DATA__") == 0 and html.count("__PHYSIS_RENDERER__") == 0,
           "template placeholders replaced")
    rep.ok("WebGL2" in html and "webgl2" in html, "WebGL2 path present")
    rep.ok("https://" not in html and "http://" not in html and "//cdn" not in html,
           "no external URLs / CDNs embedded")
    rep.ok("<link" not in html.lower(), "no external stylesheet links")
    rep.ok(not re.search(r'<script[^>]+src=', html, re.I), "no external script tags")
    for required in ("id=\"view\"", "id=\"fallback\"", "id=\"seek\"", "id=\"scene-nav\"",
                     "id=\"physis-cinematic-data\"", "id=\"quality\"", "id=\"diag\"",
                     "This view needs WebGL2"):
        rep.ok(required in html, "HTML contains " + required)
    rep.ok(html.count("<canvas") == 2 and html.count('id="view"') == 1 and html.count('id="colorbar"') == 1,
           "one WebGL canvas plus one colorbar canvas")
    for shader_token, label in (
        ("#version 300 es", "GLSL ES 3.00 shaders"),
        ("uShadowMap", "shadow sampler"),
        ("sampler3D", "3D volume textures"),
        ("gl_FragDepth", "fluid depth splat"),
        ("textureLod", "environment IBL"),
        ("aces(", "ACES tone mapping"),
        ("srgb(", "sRGB output"),
        ("uFoamRange", "foam transfer"),
        ("uExtentMax", "volume extents"),
        ("uPressureRef", "pressure reference"),
        ("uSunDir", "directional light"),
        ("normalize(uCamFwd", "perspective camera"),
    ):
        rep.ok(shader_token in html, "shader/renderer token: " + label)
    if smooth:
        rep.ok("smoothstep" in html, "soft edges / transfer functions present")


def check_js_with_node(rep, html, temp_root, label):
    node = shutil.which("node")
    if not node:
        rep.skip(label, "node not on PATH")
        return
    scripts = re.findall(r'<script(?![^>]*type="application/json")[^>]*>(.*?)</script>', html, re.S)
    checkable = [str(RENDERER)] + [("inline-" + str(i)) for i in range(len(scripts))]
    contents = [RENDERER.read_text(encoding="utf-8")] + scripts
    if len(scripts) == 0:
        rep.ok(False, label + ": no inline JS found")
        return
    all_ok = True
    for name, source in zip(checkable, contents):
        target = Path(temp_root) / ("check-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".js")
        target.write_text(source, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(target)], capture_output=True, text=True)
        if proc.returncode != 0:
            all_ok = False
            rep.ok(False, label + " node --check " + name, (proc.stderr or "")[:400])
    if all_ok:
        rep.ok(True, label + " node --check on renderer.js and " + str(len(scripts)) + " inline script(s)")
    rep.ok(len(scripts) == 1, label + " one embedded inline renderer script")
    rep.ok(RENDERER.read_text(encoding="utf-8") in html, label + " renderer.js is embedded verbatim")


def check_data_embed(rep, html, label):
    match = re.search(r'<script id="physis-cinematic-data" type="application/json">(.*?)</script>', html, re.S)
    if not rep.ok(match is not None, label + " embedded data block"):
        return None
    try:
        payload = json.loads(match.group(1))
    except Exception as exc:  # noqa: BLE001
        rep.ok(False, label + " data JSON parses", str(exc))
        return None
    rep.ok(True, label + " data JSON parses")
    return payload


def run_cinematic(binary, output, extra, timeout):
    cmd = [sys.executable, str(CINEMATIC), "--binary", str(binary), "--output", str(output), "--quiet"] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


# -------------------------------------------------------------------- main --
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default=os.environ.get("PHYSIS_BINARY", str(ROOT / "target/debug/physis")),
                        help="Physis CLI binary (default: target/debug/physis or PHYSIS_BINARY)")
    parser.add_argument("--chrome", default=None, help="explicit Chrome/Chromium executable")
    parser.add_argument("--no-chrome", action="store_true", help="skip headless Chrome checks")
    parser.add_argument("--screenshots", type=Path, default=None,
                        help="directory to keep screenshots (default: temporary, removed)")
    parser.add_argument("--full", action="store_true",
                        help="also build the full default gallery and capture 1440x900 screenshots")
    parser.add_argument("--full-output", type=Path, default=None,
                        help="path for the full gallery HTML when --full is given")
    parser.add_argument("--cache", type=Path, default=None,
                        help="optional CSV cache directory for the full build")
    parser.add_argument("--skip-smoke", action="store_true", help="skip the small build (debug only)")
    args = parser.parse_args(argv)

    binary = Path(args.binary).expanduser()
    if not binary.is_absolute():
        binary = (ROOT / binary).resolve() if not binary.is_file() else binary.resolve()
    rep = Report()
    if not rep.ok(binary.is_file(), "physis binary exists: " + str(binary),
                  "build it with cargo build -p physis-cli or pass --binary"):
        print("test_cinematic: cannot continue without the binary")
        return 1
    if not rep.ok(CINEMATIC.is_file() and RENDERER.is_file() and TEMPLATE.is_file(),
                  "cinematic.py, renderer.js and cinematic.html.in are present"):
        return 1

    temp_root = Path(tempfile.mkdtemp(prefix="physis-cinematic-test-"))
    keep_dir = args.screenshots
    if keep_dir is not None:
        keep_dir = keep_dir.expanduser().resolve()
        keep_dir.mkdir(parents=True, exist_ok=True)
    smoke_html = temp_root / "smoke" / "physis-cinematic-smoke.html"
    smoke_html.parent.mkdir(parents=True, exist_ok=True)
    chrome = None if args.no_chrome else find_chrome(args.chrome)
    all_stats = {}

    try:
        if not args.skip_smoke:
            print("== building smoke gallery (all four scenes, small grids/frames) ==")
            proc = run_cinematic(binary, smoke_html, SMOKE_BUILD_ARGS, timeout=300)
            ok = rep.ok(proc.returncode == 0 and smoke_html.is_file(),
                        "smoke build succeeds", (proc.stderr or proc.stdout or "")[-800:])
            if not ok:
                print("test_cinematic: smoke build failed")
                return 1
            html = smoke_html.read_text(encoding="utf-8")
            size_mb = len(html.encode("utf-8")) / (1024.0 * 1024.0)
            rep.ok(size_mb < 30.0, "smoke HTML under 30 MB (" + format(size_mb, ".2f") + " MB)")
            check_html_structure(rep, html)
            check_js_with_node(rep, html, temp_root, "smoke")
            payload = check_data_embed(rep, html, "smoke")
            if payload is not None:
                check_smoke_payload(rep, payload)
            if args.skip_smoke is False and not args.no_chrome and chrome is None:
                rep.skip("headless Chrome smoke screenshots", "Chrome/Chromium not found")
            elif not args.no_chrome and chrome is not None:
                print("== headless Chrome smoke checks ==")
                base_url = smoke_html.resolve().as_uri()
                states = {}
                for scene in SMOKE_SCENES:
                    query = {
                        "rigid": "scene=rigid&t=0.95&play=0&quality=medium",
                        "splash": "scene=splash&t=0.24&play=0&quality=medium",
                        "gas": "scene=gas&t=0.000225&play=0&quality=medium&mode=fire",
                        "weather": "scene=weather&t=20&play=0&quality=medium&mode=combined",
                    }[scene]
                    attrs, detail = chrome_dom_state(chrome, base_url + "#" + query, temp_root)
                    states[scene] = attrs
                    check_diag(rep, attrs, scene, "Chrome " + scene + " reaches ready state", detail)
                for name, width, height, query in SMOKE_SHOTS:
                    out = (keep_dir if keep_dir is not None else (temp_root / "shots")) / (name + ".png")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ok, detail = chrome_screenshot(chrome, base_url + "#" + query, out, width, height, 12000, temp_root)
                    if not rep.ok(ok, "Chrome screenshot " + name, detail[-300:]):
                        continue
                    stats = check_screenshot(rep, out, name, 1200, 760)
                    if stats is not None:
                        all_stats[name] = stats
                    elif keep_dir is None:
                        pass
                # pairwise distinctness between the main colour families
                if "smoke_gas_fire" in all_stats and "smoke_gas_schlieren" in all_stats:
                    diff = block_distance(all_stats["smoke_gas_fire"], all_stats["smoke_gas_schlieren"])
                    rep.ok(diff > 2.0, "gas fire and schlieren screenshots differ (block RGB distance "
                           + format(diff, ".1f") + ")")

        if args.full:
            print("== building full gallery (default parameters) ==")
            full_html = args.full_output.expanduser().resolve() if args.full_output else (temp_root / "full" / "physis-cinematic.html")
            full_html.parent.mkdir(parents=True, exist_ok=True)
            extra = []
            if args.cache is not None:
                extra += ["--cache", str(args.cache.expanduser().resolve())]
            proc = run_cinematic(binary, full_html, extra, timeout=600)
            if not rep.ok(proc.returncode == 0 and full_html.is_file(), "full build succeeds",
                          (proc.stderr or proc.stdout or "")[-800:]):
                return 1
            html = full_html.read_text(encoding="utf-8")
            size_mb = len(html.encode("utf-8")) / (1024.0 * 1024.0)
            print("      full gallery: " + str(full_html) + " (" + format(size_mb, ".2f") + " MB)")
            rep.ok(size_mb < 30.0, "full HTML under 30 MB (" + format(size_mb, ".2f") + " MB)")
            check_html_structure(rep, html)
            check_js_with_node(rep, html, temp_root, "full")
            payload = check_data_embed(rep, html, "full")
            if payload is not None:
                scenes = payload.get("scenes") or []
                rep.ok([s.get("id") for s in scenes] == list(SMOKE_SCENES), "full payload has the four scenes")
                rep.ok(all(len(s.get("times") or []) >= 4 for s in scenes), "full scenes have timelines")
                gas = next((s for s in scenes if s["id"] == "gas"), {})
                weather = next((s for s in scenes if s["id"] == "weather"), {})
                rep.ok((gas.get("gas") or {}).get("grid") == [28, 28, 28], "full gas grid is 28^3")
                rep.ok((weather.get("weather") or {}).get("grid") == [16, 16, 16], "full weather grid is 16^3")
                splash = next((s for s in scenes if s["id"] == "splash"), {})
                rep.ok((splash.get("splash") or {}).get("count") == 2099, "full splash still has 2,099 particles")
            if not args.no_chrome and chrome is None:
                rep.skip("headless Chrome full screenshots", "Chrome/Chromium not found")
            elif not args.no_chrome:
                print("== headless Chrome full screenshots ==")
                base_url = full_html.resolve().as_uri()
                target_dir = keep_dir if keep_dir is not None else (temp_root / "full-shots")
                target_dir.mkdir(parents=True, exist_ok=True)
                for scene in SMOKE_SCENES:
                    query = {
                        "rigid": "scene=rigid&t=0.95&play=0&quality=medium",
                        "splash": "scene=splash&t=0.31&play=0&quality=medium",
                        "gas": "scene=gas&t=0.000225&play=0&quality=medium&mode=fire",
                        "weather": "scene=weather&t=120&play=0&quality=medium&mode=combined",
                    }[scene]
                    attrs, detail = chrome_dom_state(chrome, base_url + "#" + query, temp_root)
                    check_diag(rep, attrs, scene, "Chrome full " + scene + " reaches ready state", detail)
                for name, width, height, query in FULL_SHOTS:
                    out = target_dir / (name + ".png")
                    ok, detail = chrome_screenshot(chrome, base_url + "#" + query, out, width, height, 20000, temp_root)
                    if not rep.ok(ok, "Chrome full screenshot " + name, detail[-300:]):
                        continue
                    stats = check_screenshot(rep, out, name, 1400, 880)
                    if stats is not None:
                        all_stats[name] = stats
                required_pairs = [
                    ("gas_fire", "gas_schlieren"), ("gas_schlieren", "gas_pressure"),
                    ("weather_combined", "weather_cloud"), ("weather_combined", "weather_smoke"),
                    ("rigid", "splash"), ("gas_fire", "weather_combined"),
                ]
                for a_name, b_name in required_pairs:
                    if a_name in all_stats and b_name in all_stats:
                        diff = block_distance(all_stats[a_name], all_stats[b_name])
                        rep.ok(diff > 1.2, a_name + " vs " + b_name + " render differently (block RGB distance "
                               + format(diff, ".2f") + ")")
                print("      full screenshots: " + str(target_dir))
    finally:
        if keep_dir is None:
            shutil.rmtree(temp_root, ignore_errors=True)
        else:
            print("      screenshots kept in " + str(keep_dir))
            # remove only the temporary work area, never the user's screenshot directory
            shutil.rmtree(temp_root, ignore_errors=True)

    print("")
    print("test_cinematic: " + str(rep.passed) + " passed, " + str(rep.failed) + " failed, "
          + str(rep.skipped) + " skipped")
    if rep.failed:
        for failure in rep.failures:
            print("  FAILED: " + failure)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
