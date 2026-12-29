"""Tests for the offline gallery builder/UI and headless visual checks.

Run with python3 examples/simulation/test_gallery.py. Unit tests need no
browser; the headless-Chrome screenshot/regression tests skip cleanly when
no Chrome/Chromium binary is available.
"""
import array
import base64
import html as html_module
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
from threading import Thread
import unittest
from unittest import mock
from urllib.request import urlopen

import gallery
import studio

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def f32_b64(values):
    samples = array.array("f", values)
    if sys.byteorder != "little":
        samples.byteswap()
    return base64.b64encode(samples.tobytes()).decode("ascii")


def decode_f32(payload):
    raw = base64.b64decode(payload)
    samples = array.array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return list(samples)


def npy_b64(shape, values):
    """Minimal NumPy .npy writer matching test_studio.write_npy_for_test."""
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': %r, }" % (tuple(shape),)
    header_len = len(header) + 1
    while (10 + header_len) % 16:
        header_len += 1
    header = header + " " * (header_len - len(header) - 1) + "\n"
    payload = struct.pack("<" + "d" * len(values), *values) if values else b""
    return base64.b64encode(b"\x93NUMPY\x01\x00" + struct.pack("<H", header_len)
                             + header.encode() + payload).decode("ascii")


def chrome_path():
    candidates = [os.environ.get("CHROME"), os.environ.get("CHROME_BIN")]
    candidates += [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


CHROME = chrome_path()


def run_chrome(arguments, timeout=90):
    assert CHROME
    with tempfile.TemporaryDirectory() as profile:
        command = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--disable-crash-reporter",
                   "--hide-scrollbars",
                   "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                   "--user-data-dir=" + profile, "--window-size=1400,1200", *arguments]
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def parse_report(dom):
    match = re.search(r'<pre id="test-report">(.*?)</pre>', dom, re.S)
    if not match:
        raise AssertionError("test report missing from DOM:\n" + dom[:2000])
    return json.loads(html_module.unescape(match.group(1)))


def png_size(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("screenshot is not a PNG")
    return struct.unpack(">II", data[16:24])


# ---------------------------------------------------------------------------
# Unit tests: CSV contract, page assembly, template wiring
# ---------------------------------------------------------------------------


class CsvContract(unittest.TestCase):
    def write(self, directory, name, text):
        path = Path(directory) / name
        path.write_text(text, encoding="utf8")
        return path

    def test_columns_are_selected_by_header_name_not_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Deliberately reordered header: positional decoding would swap x and pressure.
            path = self.write(tmp, "reordered.csv",
                              "pressure_Pa,time_s,x_m,flag\n"
                              "100000,0.0,1.5,true\n"
                              "200000,0.5,2.5,false\n")
            samples, rows, times = gallery.read_columns(path, ["x_m", "pressure_Pa", "flag"])
            self.assertEqual(rows, 2)
            self.assertEqual(times, [0.0, 0.5])
            self.assertEqual(samples, array.array("f", [1.5, 100000.0, 1.0, 2.5, 200000.0, 0.0]))
            # A slice width keeps only the z layer above the mid-plane, as before.
            slices = Path(tmp) / "volume.csv"
            lines = ["time_s,value"]
            for frame in range(2):
                for k in range(2):
                    for j in range(2):
                        for i in range(2):
                            lines.append(f"{frame * 0.5},{frame * 1000 + k * 100 + j * 10 + i}")
            slices.write_text("\n".join(lines) + "\n", encoding="utf8")
            samples, rows, times = gallery.read_columns(slices, ["value"], slice_width=2)
            self.assertEqual(rows, 16)
            self.assertEqual(list(samples), [100.0, 101.0, 110.0, 111.0,
                                             1100.0, 1101.0, 1110.0, 1111.0])
            self.assertEqual(times, [0.0, 0.5])

    def test_missing_reordered_or_bad_columns_are_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, "bad.csv", "a,b\n1,2\n")
            with self.assertRaises(ValueError) as missing:
                gallery.read_columns(path, ["pressure_Pa"])
            self.assertIn("missing", str(missing.exception))
            short = self.write(tmp, "short.csv", "a,b\n1\n")
            with self.assertRaises(ValueError) as ragged:
                gallery.read_columns(short, ["a"])
            self.assertIn("fields", str(ragged.exception))
            text = self.write(tmp, "text.csv", "a,b\n1,oops\n")
            with self.assertRaises(ValueError) as nonnumeric:
                gallery.read_columns(text, ["b"])
            self.assertIn("not numeric", str(nonnumeric.exception))
            empty = self.write(tmp, "empty.csv", "a,b\n")
            with self.assertRaises(ValueError):
                gallery.read_columns(empty, ["a"])

    def test_pack_uses_names_and_records_simulated_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "mesh.csv").write_text(
                "y_m,time_s,x_m\n0.0,0.0,1.0\n1.0,0.0,2.0\n0.5,0.5,3.0\n", encoding="utf8")
            fake = {"mesh": ([], 3, ["x_m", "y_m"])}
            with mock.patch.dict(gallery.RUNS, fake, clear=True):
                data, times = gallery.pack(Path(tmp), None)
            self.assertEqual(list(data), ["mesh"])
            self.assertEqual(decode_f32(data["mesh"]), [1.0, 0.0, 2.0, 1.0, 3.0, 0.5])
            self.assertEqual(times, {"mesh": [0.0, 0.5]})
            # Missing column names fail before any data is packed.
            bad = {"mesh": ([], 3, ["x_m", "pressure_Pa"])}
            with mock.patch.dict(gallery.RUNS, bad, clear=True), tempfile.TemporaryDirectory() as other:
                (Path(other) / "mesh.csv").write_text("time_s,x_m\n0,1\n", encoding="utf8")
                with self.assertRaises(ValueError):
                    gallery.pack(Path(other), None)

    def test_assemble_page_injects_lut_times_and_view(self):
        template = (HERE / "gallery.html.in").read_text(encoding="utf8")
        page = gallery.assemble_page(template, {"x": "AAAA"}, {"x": [0.0, 1.0]}, "Fields", "Test backend")
        self.assertNotIn("/*LUT*/", page)
        self.assertNotIn("/*TIMES*/{}", page)
        self.assertNotIn("/*MEASUREMENTS*/", page)
        self.assertNotIn("/*VIEW*/", page)
        self.assertNotIn("/*BACKEND*/", page)
        self.assertIn('"x": [0.0, 1.0]', page)
        self.assertIn("Fields", page)
        self.assertIn("Test backend", page)
        self.assertIn(json.dumps([list(rgb) for rgb in studio.INFERNO]), page)

    def test_template_derives_counts_colours_and_time(self):
        template = (HERE / "gallery.html.in").read_text(encoding="utf8")
        for marker in (
            'id="count"', "models.length+' experiments'", "const SCALE=Math.min(3,Math.max(2,window.devicePixelRatio||1))",
            "function sampleNearest", "function simTime", "function simDuration", "function packedRange",
            "function hColorbar", "function vColorbar", "function rampColor",
            "const last=Math.max(0,values.length/rowSize-1)",
            "data.splash.length/3/65", "data.mesh.length", "TRUSS_SPAN=63*8",
            "v[10]>.5", "internalReflection", "run-derived", "Square-root",
        ):
            self.assertIn(marker, template, marker)
        self.assertNotIn("Eight experiments", template)
        self.assertNotIn("Math.round(t*12)", template)
        self.assertNotIn("Math.round(t*30)", template)
        self.assertNotIn("Math.round(t*16)", template)


# ---------------------------------------------------------------------------
# Minimal synthetic runs: two frames per scene so every code path runs fast
# ---------------------------------------------------------------------------


FIXTURE_TIMES = {
    "splash": [0.0, 0.8], "collide": [0.0, 2.0], "weather": [0.0, 100.0],
    "blast": [0.0, 0.0005], "wave": [0.0, 2.5e-9], "prisms": [0.0, 2.0],
    "cloud3d": [0.0, 120.0], "burn": [0.0, 0.0006], "rotors": [0.0, 1.5],
    "cloud": [0.0, 90.0], "reaction": [0.0, 0.0007], "layers": [0.0, 1.0],
    "electrothermal": [0.0, 1.0], "snow": [0.0, 480.0], "sound": [0.0, 0.002],
    "diffraction": [0.0, 6e-15], "truss": [0.0, 0.6], "flood": [0.0, 0.9],
    "viscous": [0.0, 0.0004],
}

FIXTURE_SCENES = [
    "Splash", "Impact", "Cloud", "Pressure", "Wave", "Voltage", "Mesh", "Glass",
    "Prisms", "Wind", "Burning", "Collision", "Warm rain", "Combustion",
    "Heat exchange", "Electricity", "Snow", "Sound", "Light", "Bridge", "Flood", "Gas",
]


def fixture_payloads():
    runs = {}
    values = []
    for f in range(2):
        for p in range(2099):
            values += [0.05 + 0.9 * ((p * 37 + f * 3) % 1000) / 1000,
                       0.05 + 0.7 * ((p * 53 + f * 5) % 1000) / 1000,
                       0.05 + 0.5 * ((p * 71 + f * 7) % 1000) / 1000]
    runs["splash"] = values
    runs["collide"] = [0.5, 0.9, 0.6, 0.8, 0.3, 0.5, 0.55, 0.88, 0.62, 0.78, 0.3, 0.5]

    def weather_grid():
        values = []
        for f in range(2):
            for i in range(48 * 48):
                x = (i % 48) / 47
                y = (i // 48) / 47
                smoke = 0.0006 * max(0.0, 1 - abs(x - .5) * 2) * max(0.0, 1 - abs(y - .5 - .2 * f) * 1.6) * (0.4 + 0.4 * f)
                cloud = 0.0005 * max(0.0, 1 - abs(x - .35 - .15 * f) * 2) * max(0.0, 1 - abs(y - .75) * 2) * (0.3 + 0.5 * f)
                rain = 0.0002 * max(0.0, 1 - abs(x - .6 + .15 * f) * 2) * max(0.0, 1 - abs(y - .2 - .1 * f) * 2) * (0.2 + 0.6 * f)
                values += [smoke, cloud, rain]
        return values

    runs["weather"] = weather_grid()
    runs["cloud"] = weather_grid()

    values = []
    for f in range(2):
        for j in range(28):
            for i in range(28):
                x = (i + .5) / 28 - .5
                y = (j + .5) / 28 - .5
                r = x * x + y * y
                values.append(100000 + 500000 * math.exp(-r / 0.02) * (1 - 0.5 * f) - 60000 * math.exp(-r / 0.4))
    runs["blast"] = values

    values = []
    for f in range(2):
        for i in range(160):
            x = i / 159
            values += [math.sin(math.pi * (x - 0.2 - 0.3 * f)) ** 2,
                       1e-8 * math.sin(math.pi * (x - 0.22 - 0.3 * f)) ** 2]
    runs["wave"] = values

    values = []
    for i in range(17):
        voltage = 5 * (1 - i / 16)
        values += [voltage, voltage * 100]
    runs["plates"] = values

    cube = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    triangles = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6)]
    runs["mesh"] = [coordinate for triangle in triangles for vertex in triangle for coordinate in cube[vertex]]
    runs["optics"] = [-0.2333, 0.4, 0.9782, -0.2077, 0.0, 0.0426,
                      -0.15, 0.32, -0.9782, 0.2077, 1.0, 1.0,
                      0.1, 0.25, 1.0, 0.0, 0.0, 0.0426]
    runs["prisms"] = [-1.0, 1.0, 1.0, -1.0, -0.8, 1.0, 0.8, -1.0]

    def volume_fields(scale_smoke, scale_cloud, scale_rain):
        values = []
        for f in range(2):
            for k in range(16):
                for j in range(16):
                    for i in range(16):
                        x = (i + .5) / 16
                        z = (k + .5) / 16
                        values += [scale_smoke * max(0, 1 - abs(x - .5) * 2) * max(0, 1 - abs(z - .45 - .15 * f) * 2) * (0.3 + 0.4 * f),
                                   scale_cloud * max(0, 1 - abs(x - .35 - .15 * f) * 2) * max(0, 1 - abs(z - .7) * 2) * (0.2 + 0.5 * f),
                                   scale_rain * max(0, 1 - abs(x - .6 + .1 * f) * 2) * max(0, 1 - abs(z - .2 - .15 * f) * 2) * (0.1 + 0.6 * f)]
        return values

    runs["cloud3d"] = volume_fields(0.0006, 0.0005, 0.0002)

    values = []
    for f in range(2):
        for k in range(16):
            for j in range(16):
                for i in range(16):
                    x, y, z = (i + .5) / 16, (j + .5) / 16, (k + .5) / 16
                    heat = math.exp(-((x - .5) ** 2 + (y - .5) ** 2 + (z - .5) ** 2) / 0.05)
                    values += [1.2, 100000 + 40000 * heat - 30000 * (1 - heat) * f,
                               0.35 * (1 - 0.4 * heat * (f + 1) / 2)]
    runs["burn"] = values

    runs["rotors"] = [-1, 0.08, 0, 1.5, 1, 0, 0, 0, 1, -0.08, 0, -1.0, 0.9659258, 0, 0, -0.2588190,
                      -0.9, 0.08, 0, 1.4, 1, 0, 0, 0, 0.9, -0.08, 0, -0.9, 0.9659258, 0, 0, -0.2588190]
    runs["cross"] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]

    values = []
    for f in range(2):
        for j in range(24):
            for i in range(24):
                x, y = (i + .5) / 24, (j + .5) / 24
                temperature = 300 + 700 * math.exp(-((x - .5) ** 2 + (y - .5) ** 2) / 0.06) * (0.5 + 0.3 * f)
                products = 0.12 * math.exp(-((x - .45) ** 2 + (y - .55) ** 2) / 0.04) * (0.4 + 0.4 * f)
                values += [1.2, products, temperature]
    runs["reaction"] = values

    values = []
    for f in range(2):
        for j in range(24):
            for i in range(24):
                x, y = (i + .5) / 24, (j + .5) / 24
                values += [320 - 6 * f + 4 * math.sin(math.pi * y),
                           300 + 2 * f + 5 * math.cos(math.pi * x)]
    runs["layers"] = values

    values = []
    for f in range(2):
        for j in range(12):
            for i in range(12):
                x, y = (i + .5) / 12, (j + .5) / 12
                values += [300 + 12 * f + 6 * math.exp(-((x - .3) ** 2 + (y - .5) ** 2) / 0.05),
                           10.0 + 0.3 * f + 0.2 * math.sin(math.pi * x)]
    runs["electrothermal"] = values

    values = []
    for f in range(2):
        for j in range(32):
            for i in range(32):
                x, y = (i + .5) / 32, (j + .5) / 32
                ice = 2.0e-4 * max(0, 1 - abs(x - .2) * 2) * math.exp(-((y - .7) ** 2) / 0.05) * (0.4 + 0.3 * f)
                snow = 1.0e-4 * max(0, 1 - abs(x - .3) * 2) * math.exp(-((y - .3) ** 2) / 0.05) * (0.2 + 0.5 * f)
                values += [ice, snow]
    runs["snow"] = values

    values = []
    for f in range(2):
        for j in range(32):
            for i in range(32):
                x, y = (i + .5) / 32, (j + .5) / 32
                active = 0.0 if i in (15, 16) and 8 <= j <= 23 else 1.0
                pressure = 5 * math.sin(math.pi * (2 * x - 0.5 * (f + 1))) * math.exp(-((y - .5) ** 2) / 0.08)
                values += [active, pressure]
    runs["sound"] = values

    values = []
    for f in range(2):
        for j in range(120):
            for i in range(120):
                x, y = (i + .5) / 120, (j + .5) / 120
                active = 0.0 if i == 60 and 30 <= j <= 89 else 1.0
                field = 2 * math.sin(2 * math.pi * (3 * x - 0.2 * (f + 1))) * math.exp(-((y - .5) ** 2) / 0.1)
                values += [active, field]
    runs["diffraction"] = values

    values = []
    for f, time in enumerate((0.0, 0.6)):
        for bar in range(63):
            ax, az = (bar % 9) * 5.0, (bar // 9) * 0.5
            values += [time, ax, az, ax + 5.0, az, (4e7 if bar % 3 else -3e7) * (1 if f == 0 else 0.6),
                       0.0 if f == 0 or bar % 7 else 0.5, 1.0 if f == 1 and bar in (30, 31) else 0.0]
    runs["truss"] = values

    values = []
    for f in range(2):
        for j in range(50):
            for i in range(100):
                x, y = (i + .5) / 100, (j + .5) / 50
                bed = 0.45 * math.exp(-((x - .55) ** 2 + (y - .5) ** 2) / 0.01)
                depth = min(1.0, max(0.0, 1.0 - 3.0 * abs(x - (0.2 + 0.2 * f))) * max(0, 1 - abs(y - .5) * 2) * 1.2)
                values += [bed, depth, 2.0 * (depth > 0), 0.2 * (depth > 0)]
    runs["flood"] = values

    values = []
    for f in range(2):
        for j in range(20):
            for i in range(20):
                x, y = (i + .5) / 20, (j + .5) / 20
                pressure = 100 + 250 * math.exp(-((x - .5) ** 2 + (y - .5) ** 2) / (0.02 + 0.02 * f)) - 40 * math.exp(-((x - .2) ** 2 + (y - .2) ** 2) / 0.03)
                values += [pressure * 1000, 50 * math.sin(math.pi * x) * (0.5 + f), 20 * math.cos(math.pi * y) * (0.5 + f)]
    runs["viscous"] = values
    return {name: f32_b64(values) for name, values in runs.items()}


GALLERY_HARNESS = """<script>
window.addEventListener('load',()=>{
  const report={errors:[],scenes:[],clocks:{},moves:{}};
  const checksum=()=>{
    const data=ctx.getImageData(0,0,canvas.width,canvas.height).data;
    const sx=Math.max(1,Math.floor(canvas.width/48)),sy=Math.max(1,Math.floor(canvas.height/32));
    let sum=0,min=255,max=0;
    for(let y=0;y<canvas.height;y+=sy)for(let x=0;x<canvas.width;x+=sx){
      const i=(y*canvas.width+x)*4;
      sum=(sum*31+data[i]*3+data[i+1]*5+data[i+2]*7+data[i+3])>>>0;
      min=Math.min(min,data[i],data[i+1],data[i+2]);max=Math.max(max,data[i],data[i+1],data[i+2]);
    }
    return {sum,range:max-min};
  };
  try{
    for(let k=0;k<models.length;k++){
      select(k);
      position=0.5;render();
      const clock=el('time').textContent;
      const a=checksum();
      position=0.503;render();
      const b=checksum();
      report.clocks[models[k][0]]=clock;
      report.moves[models[k][0]]=(a.sum!==b.sum);
      if(a.range<12)report.errors.push(models[k][0]+' blank canvas (range '+a.range+')');
      report.scenes.push({name:models[k][0],title:el('name').textContent,meta:el('value').textContent});
    }
    report.count=models.length;report.headerCount=el('count').textContent;
    report.canvasBacking=canvas.width;
    report.sampleInterpolation=sample(new Float32Array([0,10,20]),1,0.5)(0);
    report.htmlTitle=document.title;
    const m=(location.hash||'').match(/scene=(\\d+)/);
    if(m){select(Number(m[1]));const t=(location.hash||'').match(/t=([0-9.]+)/);position=t?Number(t[1]):0.5;render();}
  }catch(e){report.errors.push(String(e&&e.stack||e))}
  const pre=document.createElement('pre');pre.id='test-report';pre.textContent=JSON.stringify(report);document.body.append(pre);
});
</script>"""


STUDIO_HARNESS = """<script>
function canvasStats(){
  const data=g.getImageData(0,0,view.width,view.height).data;
  let sum=0,min=255,max=0;
  for(let i=0;i<data.length;i+=4*997){sum=(sum*31+data[i])>>>0;min=Math.min(min,data[i]);max=Math.max(max,data[i])}
  return {sum,range:max-min};
}
async function pixelStats(){
  const img=document.getElementById('field-img');
  if(img.decode)await img.decode().catch(()=>{});
  const off=document.createElement('canvas');off.width=img.naturalWidth;off.height=img.naturalHeight;
  const octx=off.getContext('2d');octx.drawImage(img,0,0);
  const pix=octx.getImageData(0,0,off.width,off.height).data;
  let transparent=0,opaque=0;for(let i=3;i<pix.length;i+=4){if(pix[i]===0)transparent++;else opaque++}
  return {transparent,opaque,width:img.naturalWidth,height:img.naturalHeight};
}
function snapshot(){
  return {slice:fieldInfo.slice,range:fieldInfo.range,min:fieldInfo.min,max:fieldInfo.max,
    axes:document.querySelectorAll('#field-axes text').length,
    colorbarTicks:document.querySelectorAll('#field-colorbar-ticks span').length,
    legendTitle:document.getElementById('field-colorbar-label').textContent,
    legendUnit:document.getElementById('field-colorbar-unit').textContent,
    rangeNote:document.getElementById('field-range-note').textContent,
    status:document.getElementById('field-status').textContent};
}
window.addEventListener('load',async()=>{
  const report={errors:[]};
  try{
    const reply=await postField('/viz/field',window.__testField);
    renderFieldReply(reply,'well.npy');
    report.first=Object.assign(snapshot(),await pixelStats());
    report.first.canvas=canvasStats();
    const fitted=fitView([[0,0,0.5]],['box'],[0.5]);
    report.fit={center:fitted.center,zoom:fitted.zoom,projected:190*fitted.zoom*0.5*Math.sqrt(3)};
    report.canvasBacking=view.width;
    // Seed the page state that loadFieldFile() normally fills in so the
    // slice/range controls can re-request the field through the real UI path.
    fieldB64=window.__testField.npy_b64;fieldName=window.__testField.field;fieldMeta=window.__testField.meta;
    document.getElementById('field-z').value='1';
    document.getElementById('field-range').value='field';
    await refreshFieldView();
    report.second=Object.assign(snapshot(),await pixelStats());
    report.second.canvas=canvasStats();
    report.views=document.querySelectorAll('.field-plot:not([hidden])').length;
    report.streamlineCaveat=document.getElementById('streamline-note').textContent;
  }catch(e){report.errors.push(String(e&&e.stack||e))}
  const pre=document.createElement('pre');pre.id='test-report';pre.textContent=JSON.stringify(report);document.body.append(pre);
});
</script>"""


def gallery_fixture_page():
    template = (HERE / "gallery.html.in").read_text(encoding="utf8")
    page = gallery.assemble_page(template, fixture_payloads(), FIXTURE_TIMES, "Fixture", "Synthetic runs")
    return page.replace("</body>", GALLERY_HARNESS + "</body>")


def studio_fixture_page(payload):
    html = (HERE / "studio.html").read_text(encoding="utf8")
    html = html.replace("/*SAMPLES*/null", "null").replace("/*STATS*/null", "null")
    html = html.replace("/*LUT*/null", json.dumps([list(rgb) for rgb in studio.INFERNO]))
    html = html.replace("/*VIDEO_FPS*/12", "%g" % studio.VIDEO_FPS)
    inject = "<script>window.__testField=" + json.dumps(payload) + ";</script>"
    return html.replace("</body>", inject + STUDIO_HARNESS + "</body>")


# ---------------------------------------------------------------------------
# JavaScript syntax
# ---------------------------------------------------------------------------


class ScriptSyntax(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not on PATH for --check")
    def test_gallery_and_studio_scripts_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            gallery_page = gallery.assemble_page(
                (HERE / "gallery.html.in").read_text(encoding="utf8"), {}, {}, "Test", "CPU")
            studio_rendered = studio_fixture_page({})
            cases = {
                "gallery.js": re.findall(r"<script>(.*?)</script>", gallery_page, re.S),
                "studio-raw.js": re.findall(r"<script>(.*?)</script>", (HERE / "studio.html").read_text(encoding="utf8"), re.S)[:1],
                "studio-rendered.js": re.findall(r"<script>(.*?)</script>", studio_rendered, re.S)[:1],
            }
            for name, scripts in cases.items():
                self.assertTrue(scripts, name)
                path = Path(tmp) / name
                path.write_text(scripts[0], encoding="utf8")
                result = subprocess.run(["node", "--check", str(path)],
                                        capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, name + ": " + result.stderr)


# ---------------------------------------------------------------------------
# Headless Chrome: gallery scenes and studio field viewer
# ---------------------------------------------------------------------------


@unittest.skipUnless(CHROME, "headless Chrome/Chromium is not available")
class GalleryHeadless(unittest.TestCase):
    def test_gallery_scenes_interpolate_show_legends_and_screenshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "gallery.html"
            page.write_text(gallery_fixture_page(), encoding="utf8")
            result = run_chrome(["--virtual-time-budget=6000", "--dump-dom", page.as_uri()])
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            report = parse_report(result.stdout)
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["count"], len(FIXTURE_SCENES))
            self.assertEqual(report["headerCount"], f"{len(FIXTURE_SCENES)} experiments")
            self.assertEqual(report["htmlTitle"], f"Physis · {len(FIXTURE_SCENES)} experiments")
            self.assertEqual(report["sampleInterpolation"], 5)
            self.assertEqual(report["canvasBacking"], 2000)
            self.assertEqual([scene["name"] for scene in report["scenes"]], FIXTURE_SCENES)

            # Clocks must come from the injected simulated times, not constants.
            expected_clocks = {
                "Splash": "0.400 s", "Impact": "1.000 s", "Cloud": "50.0 s",
                "Pressure": "0.250 ms", "Wave": "1.250 ns", "Voltage": "5.000 mm",
                "Mesh": "180°", "Glass": "50%", "Prisms": "1.000 s",
                "Wind": "60.0 s", "Burning": "0.300 ms", "Collision": "0.750 s",
                "Warm rain": "45.0 s", "Combustion": "0.350 ms",
                "Heat exchange": "0.500 s", "Electricity": "0.500 s", "Snow": "240.000 s",
                "Sound": "1.000 ms", "Light": "3.000 fs", "Bridge": "0.0000 s",
                "Flood": "0.45 s", "Gas": "0.200 ms",
            }
            for name, clock in expected_clocks.items():
                self.assertEqual(report["clocks"].get(name), clock, name)

            # Scenes that stepped by nearest frame must now change within a frame.
            moving = ["Splash", "Impact", "Cloud", "Pressure", "Wave", "Voltage", "Prisms",
                      "Wind", "Burning", "Collision", "Warm rain", "Combustion", "Heat exchange",
                      "Electricity", "Snow", "Sound", "Light", "Flood", "Gas"]
            for name in moving:
                self.assertTrue(report["moves"].get(name), name + " should interpolate")
            # The truss scene is event-sampled (fracture events between frames), so it may
            # legitimately stay on one computed state; only record that it rendered.
            metas = {scene["name"]: scene["meta"] for scene in report["scenes"]}
            self.assertEqual(metas["Pressure"], "0.5 ms · 3D")
            self.assertEqual(metas["Wave"], "2.5 ns · 1D")
            self.assertEqual(metas["Combustion"], "0.7 ms · 3D")
            self.assertEqual(metas["Warm rain"], "90 s · 2D")

            # Screenshot key scenes at a fixed time; files must be real, crisp PNGs.
            indices = {scene["name"]: index for index, scene in enumerate(report["scenes"])}
            shots = {}
            for name in ("Cloud", "Pressure", "Combustion", "Flood"):
                shot = Path(tmp) / (name.lower() + ".png")
                result = run_chrome(["--virtual-time-budget=5000", "--screenshot=" + str(shot),
                                     page.as_uri() + f"#scene={indices[name]}&t=0.5"])
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                self.assertTrue(shot.is_file(), name)
                self.assertGreater(shot.stat().st_size, 15000, name)
                width, height = png_size(shot)
                self.assertGreaterEqual(width, 1200, name)
                self.assertGreaterEqual(height, 800, name)
                shots[name] = shot.read_bytes()
            self.assertNotEqual(shots["Cloud"], shots["Pressure"])
            self.assertNotEqual(shots["Combustion"], shots["Flood"])


@unittest.skipUnless(CHROME, "headless Chrome/Chromium is not available")
class StudioFieldHeadless(unittest.TestCase):
    def test_field_viewer_slice_range_axes_colourbar_and_screenshot(self):
        values = [float(i) for i in range(48)] + [100.0 + i for i in range(48)]
        values[10] = float("nan")
        payload = {
            "npy_b64": npy_b64((8, 6, 2), values), "field": "well.npy", "width": 320,
            "meta": {"field": "temperature", "unit": "K", "axis_unit": "m",
                     "origin": [0.0, 0.0], "extent": [4.0, 3.0], "shape": [8, 6, 2]},
        }
        page = studio_fixture_page(payload)
        server = studio.HTTPServer(("127.0.0.1", 0), studio.Studio)
        server.origin = f"http://127.0.0.1:{server.server_port}"
        server.binary = Path("/bin/true")
        server.html = page
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = run_chrome(["--virtual-time-budget=6000", "--dump-dom", server.origin + "/"])
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            report = parse_report(result.stdout)
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["views"], 1)
            self.assertIn("illustrative IDW", report["streamlineCaveat"])
            first, second = report["first"], report["second"]
            self.assertEqual((first["slice"], first["range"]), (0, "slice"))
            self.assertEqual((first["min"], first["max"]), (0.0, 47.0))
            self.assertEqual((first["width"], first["height"]), (320, 240))
            self.assertEqual(report["canvasBacking"], 2240)
            self.assertEqual(report["fit"]["center"], [0.0, 0.0, 0.5])
            self.assertAlmostEqual(report["fit"]["projected"], 0.88 * 320, delta=0.5)
            self.assertEqual(first["axes"], 6)
            self.assertEqual(first["colorbarTicks"], 3)
            self.assertEqual(first["legendTitle"], "temperature")
            self.assertEqual(first["legendUnit"], "[K]")
            self.assertIn("shown slice", first["rangeNote"])
            for needle in ("shape 8 × 6 × 2", "z slice 0", "shown-slice range", "extent 4 × 3 m",
                           "transparent = non-finite", "320×240 px"):
                self.assertIn(needle, first["status"], needle)
            self.assertGreater(first["transparent"], 0)
            self.assertGreater(first["opaque"], first["transparent"])
            self.assertGreater(first["canvas"]["range"], 12)
            self.assertEqual((second["slice"], second["range"]), (1, "field"))
            self.assertEqual((second["min"], second["max"]), (0.0, 147.0))
            self.assertEqual((second["width"], second["height"]), (640, 480))
            self.assertIn("whole-field range", second["status"])
            self.assertIn("whole field", second["rangeNote"])
            self.assertEqual(second["transparent"], 0)
            self.assertEqual(second["axes"], 6)

            with tempfile.TemporaryDirectory() as tmp:
                shot = Path(tmp) / "studio-field.png"
                result = run_chrome(["--virtual-time-budget=6000", "--window-size=1400,2600",
                                     "--screenshot=" + str(shot), server.origin + "/"])
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                self.assertTrue(shot.is_file())
                self.assertGreater(shot.stat().st_size, 20000)
                width, height = png_size(shot)
                self.assertGreaterEqual(width, 1200)
                self.assertGreaterEqual(height, 800)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
