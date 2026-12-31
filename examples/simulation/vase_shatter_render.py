r"""Render the motion written by the `vase_shatter` example with Blender Cycles.

    cargo run --release -p physis-sim --example vase_shatter -- motion.json
    blender -b --factory-startup -P examples/simulation/vase_shatter_render.py -- motion.json frames
    ffmpeg -framerate 30 -i frames/%04d.png -vf tpad=stop_mode=clone:stop_duration=1.5 \
        -c:v libx264 -crf 16 -pix_fmt yuv420p vase.mp4

Every pose comes from the file. This script only adds the slow motion, the
materials, the light and the camera. The last picture is held by ffmpeg because
Cycles 5.3 shades some faces black when persistent data meets a scene that has
just stopped moving.
"""
import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

parser = argparse.ArgumentParser()
parser.add_argument("motion")
parser.add_argument("out")
parser.add_argument("--frames", help="frames to render, such as 1,60,90-120, instead of the whole film")
parser.add_argument("--samples", type=int, default=40)
parser.add_argument("--percent", type=int, default=100)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

FPS = 30
data = json.load(open(args.motion))
sample, broken = data["sample"], data["broken_at"]
before = np.array(data["before"], float).reshape(len(data["before"]), -1, 7)
after = np.array(data["after"], float).reshape(len(data["after"]), -1, 7)
end = broken + sample * (len(after) - 1)

# Speed of the film against simulated time: slow just before and after the hit.
KEYS = [
    (0.20, 0.40), (0.40, 0.22), (broken - 0.012, 0.030), (broken + 0.035, 0.030),
    (broken + 0.16, 0.09), (broken + 0.50, 0.30), (end - 0.35, 0.75), (end, 0.75),
]


def film_times():
    t, times = KEYS[0][0], []
    while t < end:
        times.append(t)
        for _ in range(8):
            speed = math.exp(np.interp(t, [k[0] for k in KEYS], [math.log(k[1]) for k in KEYS]))
            t += speed / FPS / 8
    return times


times = film_times()


def poses(track, t):
    """Positions and rotations at `t` seconds into a track, between two samples."""
    x = min(max(t / sample, 0.0), len(track) - 1.0)
    i = min(int(x), len(track) - 2)
    a, b, f = track[i], track[i + 1], x - i
    b = np.where(np.sum(a[:, 3:] * b[:, 3:], axis=1, keepdims=True) < 0, b * [1, 1, 1, -1, -1, -1, -1], b)
    mix = a + (b - a) * f
    mix[:, 3:] /= np.linalg.norm(mix[:, 3:], axis=1, keepdims=True)
    return mix


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
scene = bpy.context.scene


class Nodes:
    """Small helper that builds a material around one Principled BSDF."""

    def __init__(self, name):
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.tree = self.material.node_tree
        self.shader = next(n for n in self.tree.nodes if n.type == "BSDF_PRINCIPLED")

    def add(self, kind, inputs=None, **settings):
        node = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set(node.inputs[key], value)
        return node

    def set(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def noise(self, vector, scale, detail=4.0, rough=0.55):
        return self.add(
            "ShaderNodeTexNoise",
            {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": rough},
        ).outputs["Fac"]

    def ramp(self, value, stops):
        node = self.add("ShaderNodeValToRGB", {"Fac": value})
        while len(node.color_ramp.elements) < len(stops):
            node.color_ramp.elements.new(0.5)
        for element, (at, color) in zip(node.color_ramp.elements, stops):
            element.position = at
            element.color = (*color, 1.0) if len(color) == 3 else color
        return node.outputs["Color"]

    def math(self, operation, a, b=0.0):
        node = self.add("ShaderNodeMath", operation=operation)
        self.set(node.inputs[0], a)
        self.set(node.inputs[1], b)
        return node.outputs[0]

    def bump(self, height, distance, strength=1.0):
        return self.add(
            "ShaderNodeBump", {"Height": height, "Distance": distance, "Strength": strength}
        ).outputs["Normal"]

    def surface(self, **inputs):
        for key, value in inputs.items():
            self.set(self.shader.inputs[key.replace("_", " ")], value)
        return self.material


def glaze():
    n = Nodes("glaze")
    rest = n.add("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"]
    height = n.add("ShaderNodeSeparateXYZ", {"Vector": rest}).outputs["Z"]
    # Runs of glaze: noise stretched along the height of the vase.
    drips = n.noise(n.add("ShaderNodeVectorMath", {0: rest, 1: (1, 1, 0.16)}, operation="MULTIPLY").outputs[0], 62, 5)
    cloud = n.noise(rest, 26, 7, 0.62)
    level = n.math("ADD", n.math("MULTIPLY", height, 1 / 0.285), n.math("MULTIPLY", n.math("SUBTRACT", drips, 0.5), 0.55))
    level = n.math("ADD", level, n.math("MULTIPLY", n.math("SUBTRACT", cloud, 0.5), 0.25))
    color = n.ramp(level, [
        (0.00, (0.33, 0.24, 0.15)), (0.10, (0.085, 0.150, 0.160)), (0.32, (0.009, 0.078, 0.118)),
        (0.62, (0.008, 0.108, 0.150)), (0.84, (0.050, 0.270, 0.275)), (1.0, (0.36, 0.43, 0.36)),
    ])
    speck = n.ramp(n.noise(rest, 900, 2), [(0.66, (0, 0, 0)), (0.72, (1, 1, 1))])
    mixed = n.add("ShaderNodeMix", data_type="RGBA")
    n.set(mixed.inputs["Factor"], n.math("MULTIPLY", speck, 0.35))
    n.set(mixed.inputs[6], color)
    n.set(mixed.inputs[7], (0.42, 0.36, 0.24, 1))
    return n.surface(
        Base_Color=mixed.outputs[2], Roughness=0.32, IOR=1.52, Coat_Weight=1.0,
        Coat_Roughness=0.045, Normal=n.bump(cloud, 0.0004, 0.5),
    )


def inner_glaze():
    n = Nodes("inner glaze")
    rest = n.add("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"]
    color = n.ramp(n.noise(rest, 40, 5), [(0.3, (0.60, 0.55, 0.45)), (0.7, (0.74, 0.70, 0.61))])
    return n.surface(Base_Color=color, Roughness=0.22, IOR=1.5, Coat_Weight=0.5, Coat_Roughness=0.08)


def clay():
    n = Nodes("clay")
    rest = n.add("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"]
    grain = n.noise(rest, 1500, 6, 0.7)
    color = n.ramp(grain, [(0.3, (0.52, 0.41, 0.30)), (0.7, (0.76, 0.66, 0.53))])
    return n.surface(Base_Color=color, Roughness=0.92, Normal=n.bump(grain, 0.0006, 0.9))


def floor_material():
    """Honed limestone tiles, 60 cm wide."""
    n = Nodes("floor")
    at = n.add("ShaderNodeNewGeometry").outputs["Position"]
    shifted = n.add("ShaderNodeVectorMath", {0: at, 1: (0.17, 0.21, 0)}, operation="ADD").outputs[0]
    tiles = n.add("ShaderNodeTexBrick", {
        "Vector": shifted, "Color1": (0.0, 0.0, 0.0, 1), "Color2": (1, 1, 1, 1), "Mortar": (0.5, 0.5, 0.5, 1),
        "Scale": 1.0, "Mortar Size": 0.0016, "Mortar Smooth": 0.25, "Brick Width": 0.6, "Row Height": 0.6,
    }, offset=0.0)
    # Move the pattern from tile to tile, so that no vein crosses a joint.
    own = n.add("ShaderNodeVectorMath", {0: tiles.outputs["Color"], 1: (9, 7, 5)}, operation="MULTIPLY").outputs[0]
    local = n.add("ShaderNodeVectorMath", {0: at, 1: own}, operation="ADD").outputs[0]
    cloud = n.noise(local, 5.0, 9, 0.6)
    fine = n.noise(local, 60, 8, 0.66)
    tone = n.math("ADD", n.math("MULTIPLY", cloud, 0.65), n.math("MULTIPLY", fine, 0.35))
    stone = n.ramp(tone, [(0.36, (0.245, 0.200, 0.150)), (0.50, (0.390, 0.330, 0.258)), (0.64, (0.500, 0.440, 0.360))])
    mixed = n.add("ShaderNodeMix", data_type="RGBA")
    n.set(mixed.inputs["Factor"], tiles.outputs["Fac"])
    n.set(mixed.inputs[6], stone)
    n.set(mixed.inputs[7], (0.115, 0.098, 0.080, 1))
    rough = n.math("ADD", 0.17, n.math("MULTIPLY", n.noise(local, 14, 6, 0.6), 0.32))
    rough = n.math("ADD", rough, n.math("MULTIPLY", tiles.outputs["Fac"], 0.4))
    height = n.math("SUBTRACT", n.math("MULTIPLY", fine, 0.12), tiles.outputs["Fac"])
    return n.surface(Base_Color=mixed.outputs[2], Roughness=rough, IOR=1.5, Normal=n.bump(height, 0.001, 0.6))


def solid(name, part, materials):
    vertices = np.array(part["v"], float).reshape(-1, 3)
    faces = np.array(part["f"], np.int32).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((vertices - part["centre"]).tolist(), [], faces.tolist())
    for material in materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", np.array(part["k"], np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    rest = mesh.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    rest.data.foreach_set("vector", vertices.astype(np.float32).ravel())
    mesh.set_sharp_from_angle(angle=math.radians(38))
    mesh.update()
    item = bpy.data.objects.new(name, mesh)
    item.rotation_mode = "QUATERNION"
    scene.collection.objects.link(item)
    return item


def show(item, visible, frame):
    item.hide_render = not visible
    item.keyframe_insert("hide_render", frame=frame)


materials = [glaze(), inner_glaze(), clay()]
crumb_glaze = Nodes("crumb glaze").surface(Base_Color=(0.006, 0.07, 0.10, 1), Roughness=0.15)
whole = solid("vase", data["whole"], materials)
shards = [solid(f"shard {i}", part, materials) for i, part in enumerate(data["shards"])]
hit = next(i for i, t in enumerate(times) if t >= broken) + 1

for frame, t in enumerate(times, 1):
    if frame <= hit:
        pose = poses(before, t)[0]
        whole.location, whole.rotation_quaternion = pose[:3], pose[3:]
        whole.keyframe_insert("location", frame=frame)
        whole.keyframe_insert("rotation_quaternion", frame=frame)
    if frame >= hit - 1:
        for item, pose in zip(shards, poses(after, max(t - broken, 0.0))):
            item.location, item.rotation_quaternion = pose[:3], pose[3:]
            item.keyframe_insert("location", frame=frame)
            item.keyframe_insert("rotation_quaternion", frame=frame)
rng = np.random.default_rng(3)
crumbs = []
for i, chip in enumerate(data["chips"]):
    corners = rng.normal(size=(9, 3))
    corners *= chip["radius"] / np.linalg.norm(corners, axis=1, keepdims=True) * [1.35, 1.0, 0.7]
    mesh = bpy.data.meshes.new(f"chip {i}")
    shape = bmesh.new()
    for corner in corners:
        shape.verts.new(corner)
    bmesh.ops.convex_hull(shape, input=shape.verts)
    shape.to_mesh(mesh)
    shape.free()
    mesh.materials.append(materials[2] if rng.random() < 0.7 else crumb_glaze)
    item = bpy.data.objects.new(f"chip {i}", mesh)
    scene.collection.objects.link(item)
    crumbs.append(item)
    path = np.array(chip["path"], float).reshape(-1, 3)
    clock = np.arange(len(path)) * sample
    turn, axis = rng.uniform(0, 6.3, 3), rng.normal(size=3)
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    for frame in range(hit - 1, len(times) + 1):
        t = max(times[frame - 1] - broken, 0.0)
        item.location = [np.interp(t, clock, path[:, k]) for k in range(3)]
        # The spheres carry no spin; let the drawn crumb tumble as it travels.
        item.rotation_euler = turn + axis * 60 * np.interp(t, clock, travelled)
        item.keyframe_insert("location", frame=frame)
        item.keyframe_insert("rotation_euler", frame=frame)
show(whole, True, 1)
show(whole, False, hit)
for item in shards + crumbs:
    show(item, False, 1)
    show(item, True, hit)

bpy.ops.mesh.primitive_plane_add(size=30)
bpy.context.object.data.materials.append(floor_material())
wall = Nodes("wall").surface(Base_Color=(0.20, 0.215, 0.205, 1), Roughness=0.9)
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 3.4, 0), rotation=(math.pi / 2, 0, 0))
bpy.context.object.data.materials.append(wall)


def area(name, at, target, size, power, color):
    light = bpy.data.lights.new(name, "AREA")
    light.shape, light.size, light.size_y = "RECTANGLE", *size
    light.energy, light.color = power, color
    item = bpy.data.objects.new(name, light)
    item.location = at
    item.rotation_euler = (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(item)


area("window", (-2.3, 0.9, 1.9), (0.1, 0, 0.1), (0.7, 1.1), 125, (1.0, 0.88, 0.74))
area("sky", (1.9, -1.0, 2.3), (0.1, 0, 0.1), (1.6, 1.6), 20, (0.72, 0.84, 1.0))
area("ceiling", (0.2, -0.4, 3.2), (0.1, 0, 0), (3.0, 3.0), 13, (0.95, 0.97, 1.0))
area("back", (1.1, 2.6, 1.5), (0.1, 0, 0.1), (0.5, 1.3), 34, (1.0, 0.86, 0.70))

world = bpy.data.worlds.new("room")
scene.world = world
world.use_nodes = True
room = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles/studiolights/world/interior.exr")
if os.path.exists(room):
    image = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    image.image = bpy.data.images.load(room)
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    world.node_tree.links.new(image.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = 0.42

camera = bpy.data.cameras.new("camera")
eye = bpy.data.objects.new("camera", camera)
scene.collection.objects.link(eye)
scene.camera = eye
camera.lens = 58
camera.dof.use_dof = True
camera.dof.aperture_fstop = 4.0
centre = before[-1][0][:3]
aim = None
for frame, t in enumerate(times, 1):
    late = min(max((t - broken) / 0.9, 0.0), 1.0)
    late = late * late * (3 - 2 * late)
    pose = poses(before, t)[0]
    goal = np.array([centre[0] + 0.03, 0.0, max(0.55 * (pose[2] - 0.13) + 0.13, 0.13) - 0.06 * late])
    aim = goal if aim is None else aim + 0.25 * (goal - aim)
    at = Vector((centre[0] + 0.22 + 0.10 * late, -1.42 - 0.16 * late, 0.36 + 0.16 * late))
    eye.location = at
    eye.rotation_euler = (Vector(aim) - at).to_track_quat("-Z", "Y").to_euler()
    camera.dof.focus_distance = (Vector((centre[0], -0.05, 0.08)) - at).length
    eye.keyframe_insert("location", frame=frame)
    eye.keyframe_insert("rotation_euler", frame=frame)
    camera.dof.keyframe_insert("focus_distance", frame=frame)

scene.render.engine = "CYCLES"
devices = bpy.context.preferences.addons["cycles"].preferences
for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
    try:
        devices.compute_device_type = kind
    except TypeError:
        continue
    devices.get_devices()
    for device in devices.devices:
        device.use = device.type == kind
    if any(d.use for d in devices.devices):
        scene.cycles.device = "GPU"
        break
scene.cycles.samples = args.samples
scene.cycles.use_denoising = True
scene.cycles.denoising_use_gpu = True
scene.cycles.max_bounces = 6
scene.render.use_persistent_data = True
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.5
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.render.resolution_percentage = args.percent
scene.render.fps = FPS
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.frame_start, scene.frame_end = 1, len(times)
print(f"{len(times)} frames, the vase breaks at frame {hit}")

os.makedirs(args.out, exist_ok=True)
if args.frames:
    chosen = []
    for part in args.frames.split(","):
        first, _, last = part.partition("-")
        chosen.extend(range(int(first), int(last or first) + 1))
    for frame in chosen:
        scene.frame_set(frame)
        scene.render.filepath = os.path.join(os.path.abspath(args.out), f"{frame:04}.png")
        bpy.ops.render.render(write_still=True)
else:
    scene.render.filepath = os.path.join(os.path.abspath(args.out), "####.png")
    bpy.ops.render.render(animation=True)
