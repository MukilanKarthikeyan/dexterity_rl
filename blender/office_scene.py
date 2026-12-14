"""Build an office-desk render of an exported chopstick-hand episode (Blender 3.6+ and 4.x).

Run from the folder that holds anim.json and meshes.npz:
    Blender > Scripting > Open > office_scene.py > Run Script        or        blender --python office_scene.py
Creates: the animated hand (blue anodised links, dark housing), two bamboo chopsticks, the object, a robot forearm on the
wrist, a walnut desk (top at Z = 0) with a monitor, keyboard and mug, two walls with a daylight window, and a camera.
Then Render > Render Animation (Cycles).  Units are metres, Z up.
"""
import bpy, bmesh, json, os, math
import numpy as np
from mathutils import Quaternion, Vector

# ------------------------------------------------------------------ CONFIG
CONFIG = dict(
    pkg="",                                   # folder with anim.json; empty = next to this script / the .blend
    hand=(0.10, 0.27, 0.68), hand_metal=0.75, hand_rough=0.30,   # anodised aluminium blue
    housing=(0.025, 0.025, 0.03),
    stick=(0.76, 0.58, 0.35), obj=(0.78, 0.05, 0.04),
    samples=128, resolution=(1920, 1080), engine="CYCLES",       # or "BLENDER_EEVEE_NEXT" / "BLENDER_EEVEE" for quick previews
    cam_azimuth=215.0, cam_elevation=-16.0, cam_distance=0.62, lens_mm=50.0, fstop=4.0,
    forearm=True,
)


def find_pkg():
    cands = [CONFIG["pkg"]]
    try: cands.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError: pass
    cands += [os.path.dirname(bpy.path.abspath(t.filepath)) for t in bpy.data.texts if t.filepath]
    cands.append(bpy.path.abspath("//"))
    for c in cands:
        if c and os.path.exists(os.path.join(c, "anim.json")): return c
    raise RuntimeError("anim.json not found: set CONFIG['pkg'] to the exported folder")


PKG = find_pkg()
A = json.load(open(os.path.join(PKG, "anim.json")))
M = np.load(os.path.join(PKG, "meshes.npz"))
WS = Vector(A["workspace"]); WS.z = A["table_z"]
N = len(A["frames"])

# ------------------------------------------------------------------ scene reset (objects only, keeps this script)
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
    for b in list(coll):
        if b.users == 0: coll.remove(b)
sc = bpy.context.scene
root = bpy.data.collections.get("ChopstickScene") or bpy.data.collections.new("ChopstickScene")
if root.name not in sc.collection.children: sc.collection.children.link(root)


def link(o): root.objects.link(o); return o


# ------------------------------------------------------------------ materials
def principled(name, color, metal=0.0, rough=0.5, emit=None, emit_strength=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = rough
    if emit is not None:
        for key in ("Emission Color", "Emission"):
            if key in b.inputs: b.inputs[key].default_value = (*emit, 1); break
        if "Emission Strength" in b.inputs: b.inputs["Emission Strength"].default_value = emit_strength
    return m


def walnut():
    m = principled("walnut", (0.2, 0.1, 0.05), rough=0.42); nt = m.node_tree; n = nt.nodes
    tc = n.new("ShaderNodeTexCoord"); mp = n.new("ShaderNodeMapping"); wv = n.new("ShaderNodeTexWave"); nz = n.new("ShaderNodeTexNoise")
    mx = n.new("ShaderNodeMath"); mx.operation = "ADD"; cr = n.new("ShaderNodeValToRGB")
    mp.inputs["Scale"].default_value = (1.0, 9.0, 1.0)
    wv.inputs["Scale"].default_value = 3.0; wv.inputs["Distortion"].default_value = 7.0; wv.inputs["Detail"].default_value = 4.0
    nz.inputs["Scale"].default_value = 40.0
    cr.color_ramp.elements[0].color = (0.07, 0.035, 0.018, 1); cr.color_ramp.elements[1].color = (0.30, 0.16, 0.075, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], mx.inputs[0]); nt.links.new(nz.outputs["Fac"], mx.inputs[1])
    nt.links.new(mx.outputs["Value"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], n.get("Principled BSDF").inputs["Base Color"])
    return m


MAT = dict(hand=principled("hand_blue", CONFIG["hand"], CONFIG["hand_metal"], CONFIG["hand_rough"]),
           housing=principled("housing", CONFIG["housing"], 0.3, 0.45),
           stick=principled("bamboo", CONFIG["stick"], 0.0, 0.55), object=principled("object", CONFIG["obj"], 0.0, 0.32),
           desk=walnut(), metal=principled("black_metal", (0.02, 0.02, 0.022), 0.8, 0.35), wall=principled("wall", (0.82, 0.81, 0.78), 0.0, 0.92),
           floor=principled("floor", (0.33, 0.30, 0.27), 0.0, 0.65), screen=principled("screen", (0.01, 0.01, 0.012), 0.0, 0.2, emit=(0.25, 0.42, 0.75), emit_strength=1.5),
           ceramic=principled("ceramic", (0.9, 0.9, 0.88), 0.0, 0.18), keys=principled("keys", (0.12, 0.12, 0.13), 0.0, 0.55),
           window=principled("window", (1, 1, 1), 0.0, 1.0, emit=(1.0, 0.97, 0.92), emit_strength=6.0))


# ------------------------------------------------------------------ geometry helpers
def mesh_obj(name, verts, faces, mat, smooth=True, split=35):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); me.update()
    if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    o = link(bpy.data.objects.new(name, me)); o.data.materials.append(mat)
    if smooth and split:
        md = o.modifiers.new("edges", "EDGE_SPLIT"); md.split_angle = math.radians(split)
    return o


def box(name, size, loc, mat):
    sx, sy, sz = (s / 2 for s in size)
    v = [(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = mesh_obj(name, v, f, mat, smooth=False); o.location = loc
    bv = o.modifiers.new("bevel", "BEVEL"); bv.width = min(size) * 0.08; bv.segments = 3
    return o


def cylinder(name, r, h, loc, mat, n=48):
    ang = [2 * math.pi * i / n for i in range(n)]
    v = [(r * math.cos(a), r * math.sin(a), -h / 2) for a in ang] + [(r * math.cos(a), r * math.sin(a), h / 2) for a in ang]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    o = mesh_obj(name, v, f, mat, smooth=True, split=40); o.location = loc
    return o


def plane(name, w, h, loc, rot, mat):
    v = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)]
    o = mesh_obj(name, v, [(0, 1, 2, 3)], mat, smooth=False); o.location = loc; o.rotation_euler = rot
    return o


def animate(o, track):
    o.rotation_mode = "QUATERNION"
    for i, p in enumerate(track):
        o.location = p[:3]; o.rotation_quaternion = Quaternion(p[3:7])
        o.keyframe_insert("location", frame=i + 1); o.keyframe_insert("rotation_quaternion", frame=i + 1)


# ------------------------------------------------------------------ the episode
for k, gd in enumerate(A["geoms"]):
    v = M[gd["mesh"] + "_v"]; f = M[gd["mesh"] + "_f"]
    o = mesh_obj(gd["name"], v, f, MAT[gd["cls"]], smooth=True, split=30 if gd["cls"] != "object" else 40)
    animate(o, [fr[k] for fr in A["frames"]])

if CONFIG["forearm"]:          # robot forearm on the wrist: the hand's fingers point along the wrist frame's -Z, so the arm runs along +Z
    wrist = link(bpy.data.objects.new("wrist_frame", None)); wrist.empty_display_size = 0.03
    animate(wrist, A["wrist"])
    arm = cylinder("forearm", 0.036, 0.34, (0, 0, 0.19), MAT["housing"]); arm.parent = wrist
    cuff = cylinder("forearm_cuff", 0.041, 0.03, (0, 0, 0.035), MAT["hand"]); cuff.parent = wrist

# ------------------------------------------------------------------ office
box("desk_top", (1.6, 0.8, 0.035), (WS.x + 0.1, WS.y - 0.05, WS.z - 0.0175), MAT["desk"])
for sx in (-1, 1):
    for sy in (-1, 1):
        box(f"desk_leg_{sx}{sy}", (0.04, 0.04, 0.72), (WS.x + 0.1 + sx * 0.74, WS.y - 0.05 + sy * 0.34, WS.z - 0.395), MAT["metal"])
plane("floor", 10, 10, (WS.x, WS.y, WS.z - 0.755), (0, 0, 0), MAT["floor"])
plane("wall_back", 6, 3, (WS.x, WS.y - 0.55, WS.z + 0.75), (math.radians(90), 0, 0), MAT["wall"])
plane("wall_side", 6, 3, (WS.x - 1.1, WS.y, WS.z + 0.75), (math.radians(90), 0, math.radians(90)), MAT["wall"])
plane("window", 0.9, 0.7, (WS.x + 0.35, WS.y - 0.545, WS.z + 0.75), (math.radians(90), 0, 0), MAT["window"])
# monitor, keyboard, mug: behind and beside the work area, clear of the hand
mx, my = WS.x - 0.32, WS.y - 0.33
box("monitor_foot", (0.22, 0.16, 0.012), (mx, my, WS.z + 0.006), MAT["metal"])
box("monitor_neck", (0.04, 0.03, 0.28), (mx, my - 0.03, WS.z + 0.15), MAT["metal"])
box("monitor_shell", (0.6, 0.03, 0.36), (mx, my - 0.02, WS.z + 0.36), MAT["metal"])
box("monitor_screen", (0.57, 0.004, 0.33), (mx, my - 0.002, WS.z + 0.36), MAT["screen"])
box("keyboard", (0.44, 0.14, 0.022), (WS.x - 0.42, WS.y + 0.02, WS.z + 0.011), MAT["keys"])
mug = cylinder("mug", 0.04, 0.095, (WS.x + 0.42, WS.y - 0.28, WS.z + 0.0475), MAT["ceramic"])

# ------------------------------------------------------------------ lights and world
def light(name, kind, energy, loc, rot, size=1.0, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, kind); ld.energy = energy; ld.color = color
    if kind == "AREA": ld.size = size
    o = link(bpy.data.objects.new(name, ld)); o.location = loc; o.rotation_euler = rot
    return o


light("window_light", "AREA", 220, (WS.x + 0.35, WS.y - 0.5, WS.z + 0.75), (math.radians(-90), 0, 0), size=0.9, color=(1.0, 0.97, 0.92))
light("ceiling_key", "AREA", 120, (WS.x + 0.25, WS.y + 0.25, WS.z + 1.2), (math.radians(-15), math.radians(10), 0), size=1.2, color=(1.0, 0.95, 0.88))
light("rim", "AREA", 40, (WS.x - 0.6, WS.y + 0.6, WS.z + 0.5), (math.radians(60), 0, math.radians(-135)), size=0.5)
if sc.world is None: sc.world = bpy.data.worlds.new("World")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.55, 0.6, 0.66, 1); bg.inputs["Strength"].default_value = 0.35

# ------------------------------------------------------------------ camera (same view as the MuJoCo hero camera)
target = WS + Vector((0, 0, 0.07))
az, el, dist = math.radians(CONFIG["cam_azimuth"]), math.radians(CONFIG["cam_elevation"]), CONFIG["cam_distance"]
fwd = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
aim = link(bpy.data.objects.new("camera_target", None)); aim.location = target
cd = bpy.data.cameras.new("camera"); cd.lens = CONFIG["lens_mm"]; cd.dof.use_dof = True; cd.dof.focus_object = aim; cd.dof.aperture_fstop = CONFIG["fstop"]
cam = link(bpy.data.objects.new("camera", cd)); cam.location = target - dist * fwd
tr = cam.constraints.new("TRACK_TO"); tr.target = aim; tr.track_axis = "TRACK_NEGATIVE_Z"; tr.up_axis = "UP_Y"
sc.camera = cam

# ------------------------------------------------------------------ render settings
sc.frame_start, sc.frame_end = 1, N; sc.render.fps = A["fps"]
sc.render.resolution_x, sc.render.resolution_y = CONFIG["resolution"]; sc.render.resolution_percentage = 100
sc.render.filepath = os.path.join(PKG, "render", "frame_")
try: sc.render.engine = CONFIG["engine"]
except TypeError: sc.render.engine = "BLENDER_EEVEE"
if sc.render.engine == "CYCLES":
    sc.cycles.samples = CONFIG["samples"]; sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind; prefs.get_devices()
                gpus = [dv for dv in prefs.devices if dv.type != "CPU"]
                if gpus:
                    for dv in prefs.devices: dv.use = dv.type != "CPU"
                    sc.cycles.device = "GPU"; break
            except TypeError: continue
    except KeyError: pass
for vt in ("AgX", "Filmic"):
    try: sc.view_settings.view_transform = vt; break
    except TypeError: continue
sc.frame_set(1)
ep = A["episode"]
print(f"built {len(A['geoms'])} animated parts over {N} frames ({ep['object']}, {'success' if ep['success'] else 'fail'}, lift {ep['lift_cm']} cm); renders go to {sc.render.filepath}")
