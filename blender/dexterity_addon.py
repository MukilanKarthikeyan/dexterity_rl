"""Dexterity RL motion: Blender add-on for rendering simulated Wuji-hand episodes (chopsticks, typing, piano) in your own scene.

Install: Edit > Preferences > Add-ons > Install from Disk > this file, then enable it.
  Sidebar (N) > Dexterity:  Build rig (rig_<task>.npz), Build office set, Import motion.
  File > Import > Dexterity motion (.json).
Each task's parts are named "<task>:<part>" and parented to an empty "anchor_<task>": move the anchor to move the whole task.
Importing a motion only rewrites keyframes of that task's parts (location, rotation, and object colour for keys), swaps the
chopstick target's mesh, and maps the episode's image sequence (monitor text, falling notes) onto its display surface.
Materials, lights, cameras and props you change are left alone, so the hands move identically however the scene is dressed.
See README.md in the kit.
"""
bl_info = {"name": "Dexterity RL motion", "author": "dexterity_rl", "version": (2, 0, 0), "blender": (3, 6, 0),
           "location": "File > Import > Dexterity motion; 3D View > Sidebar > Dexterity", "category": "Import-Export",
           "description": "Build Wuji hand rigs and an office set; import simulated episodes as keyframes"}

import bpy, json, math, os
import numpy as np
from mathutils import Matrix, Quaternion, Vector, Euler
from bpy.props import StringProperty, IntProperty, BoolProperty
from bpy_extras.io_utils import ImportHelper

FORMAT = "dexterity-motion/2"
OFFICE = "Office Set"
# must match PLACEMENT in src/export_blender.py: sim point `ref` lands on `at`, task turned by `yaw` degrees
PLACEMENT = {"chopsticks": dict(ref=(0, 0, 0), at=(0, 0, 0), yaw=0),
             "typing": dict(ref=(0.095, -0.01, 0.012), at=(-0.6, -0.25, 0.0), yaw=180),
             "piano": dict(ref=(0.0, 0.0, 0.0), at=(-0.2, 1.75, -0.035), yaw=0)}
FLOOR_Z = -0.755
WARM = (1.0, 0.456, 0.147)            # 3000 K blackbody in linear RGB (used when the light has no temperature setting)


# ------------------------------------------------------------------ small helpers
def collection(name):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(c)
    return c


def anchor(task):
    """get or create the task's anchor empty at its default office placement"""
    a = bpy.data.objects.get(f"anchor_{task}")
    if a: return a
    p = PLACEMENT[task]; rz = math.radians(p["yaw"])
    a = bpy.data.objects.new(f"anchor_{task}", None); a.empty_display_type = "ARROWS"; a.empty_display_size = 0.1
    collection(f"Dexterity {task}").objects.link(a)
    a.rotation_euler = (0, 0, rz); a.location = Vector(p["at"]) - Matrix.Rotation(rz, 3, "Z") @ Vector(p["ref"])
    return a


def principled(name, color, metal=0.0, rough=0.5, emit=None, strength=0.0):
    m = bpy.data.materials.get(name)
    if m: return m                                          # never overwrite a material the user may have edited
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = rough
    if emit is not None: set_emission(b, emit, strength)
    return m


def set_emission(bsdf, color, strength):
    for k in ("Emission Color", "Emission"):
        if k in bsdf.inputs: bsdf.inputs[k].default_value = (*color, 1); break
    if "Emission Strength" in bsdf.inputs: bsdf.inputs["Emission Strength"].default_value = strength


def glow_material(name, color, rough=0.35, gain=6.0):
    """keys: emission colour comes from the object's colour (black = off), keyframed by motion imports"""
    m = bpy.data.materials.get(name)
    if m: return m
    m = principled(name, color, 0.0, rough); nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    em = b.inputs.get("Emission Color") or b.inputs.get("Emission")
    nt.links.new(oi.outputs["Color"], em)                   # off = black = no light; works on every Blender version
    if "Emission Strength" in b.inputs: b.inputs["Emission Strength"].default_value = gain
    return m


def materials():
    return dict(hand=principled("dex_hand_blue", (0.10, 0.27, 0.68), 0.75, 0.30), housing=principled("dex_housing", (0.025, 0.025, 0.03), 0.3, 0.45),
                stick=principled("dex_bamboo", (0.76, 0.58, 0.35), 0.0, 0.55), object=principled("dex_object", (0.78, 0.05, 0.04), 0.0, 0.32),
                keycap=glow_material("dex_keycap", (0.86, 0.85, 0.82)), key_white=glow_material("dex_key_white", (0.92, 0.9, 0.84), 0.25),
                key_black=glow_material("dex_key_black", (0.015, 0.015, 0.017), 0.3), base=principled("dex_base", (0.05, 0.05, 0.055), 0.2, 0.5))


def new_mesh(name, verts, faces, smooth=True, uv=False):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces]); me.update()
    if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if uv:                                                  # planes: UV = (x, y) normalised, so images map the right way up
        lay = me.uv_layers.new(); xs = [v[0] for v in verts]; ys = [v[1] for v in verts]
        for loop in me.loops:
            v = verts[loop.vertex_index]; lay.data[loop.index].uv = ((v[0] - min(xs)) / (max(xs) - min(xs)), (v[1] - min(ys)) / (max(ys) - min(ys)))
    return me


def add_object(name, me, mat, coll, split=30, parent=None):
    o = bpy.data.objects.new(name, me); coll.objects.link(o)
    if mat: me.materials.append(mat)
    if split: md = o.modifiers.new("dex_smooth", "EDGE_SPLIT"); md.split_angle = math.radians(split)
    if parent: o.parent = parent; o.matrix_parent_inverse = Matrix.Identity(4)
    return o


def box(name, size, loc, mat, coll, bevel=True, parent=None):
    sx, sy, sz = (s / 2 for s in size)
    v = [(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = add_object(name, new_mesh(name, v, f, smooth=False), mat, coll, split=0, parent=parent); o.location = loc
    if bevel: bv = o.modifiers.new("bevel", "BEVEL"); bv.width = min(size) * 0.08; bv.segments = 3
    return o


def cylinder(name, r, h, loc, mat, coll, n=48, parent=None):
    a = [2 * math.pi * i / n for i in range(n)]
    v = [(r * math.cos(t), r * math.sin(t), -h / 2) for t in a] + [(r * math.cos(t), r * math.sin(t), h / 2) for t in a]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    o = add_object(name, new_mesh(name, v, f), mat, coll, split=40, parent=parent); o.location = loc
    return o


def plane(name, w, h, loc, rot, mat, coll, parent=None):
    v = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)]
    o = add_object(name, new_mesh(name, v, [(0, 1, 2, 3)], smooth=False, uv=True), mat, coll, split=0, parent=parent)
    o.location = loc; o.rotation_euler = rot
    return o


def warm_light(name, kind, energy, loc, rot, coll, size=0.5, kelvin=3000):
    ld = bpy.data.lights.new(name, kind); ld.energy = energy
    if kind == "AREA": ld.size = size
    try: ld.use_temperature = True; ld.temperature = kelvin             # Blender versions with a light temperature setting
    except AttributeError: ld.color = WARM if kelvin <= 3500 else (1.0, 0.95, 0.9)
    o = bpy.data.objects.new(name, ld); coll.objects.link(o); o.location = loc; o.rotation_euler = rot
    return o


# ------------------------------------------------------------------ rig
def legend(name, text, verts, cap, coll):
    """a keycap's printed legend: flat text just above the cap top, parented to the cap so it moves with the key"""
    v = np.asarray(verts); top = float(v[:, 2].max()); w = float(np.ptp(v[:, 0]))
    cu = bpy.data.curves.new(name + "_legend", "FONT"); cu.body = text; cu.align_x = "CENTER"; cu.align_y = "CENTER"
    two = "\n" in text; cu.size = min(0.0065 if not two else 0.0046, 0.9 * w / max(1, max(len(t) for t in text.split("\n"))) * 1.6)
    if two: cu.space_line = 0.9
    mat = bpy.data.materials.get("dex_legend") or principled("dex_legend", (0.05, 0.05, 0.06), 0.0, 0.6)
    cu.materials.append(mat)
    o = bpy.data.objects.new(name + "_legend", cu); coll.objects.link(o); o.parent = cap; o.matrix_parent_inverse = Matrix.Identity(4)
    o.location = (float(v[:, 0].mean()), float(v[:, 1].mean()), top + 0.0002)
    return o


def build_rig(path, context):
    z = np.load(path, allow_pickle=False); meta = json.loads(str(z["meta"])); task = meta["task"]
    coll = collection(f"Dexterity {task}"); anc = anchor(task); mats = materials(); made = 0
    for n in sorted({k.split("|")[0] for k in z.files if "|" in k}):
        name = f"{task}:{n}"
        if bpy.data.objects.get(name): continue             # keep the user's existing (possibly restyled) part
        cls = str(z[n + "|cls"]); o = add_object(name, new_mesh(name, z[n + "|v"], z[n + "|f"], smooth=cls in ("hand", "housing", "stick")), mats[cls], coll,
                                                 split=30 if cls in ("hand", "housing", "stick") else 0, parent=anc)
        if cls in ("keycap", "key_white", "key_black"): o.color = (0, 0, 0, 0)
        lab = meta.get("legends", {}).get(n)
        if lab: legend(name, lab, z[n + "|v"], o, coll)
        if n + "|pose" in z.files:
            p = z[n + "|pose"]; o.location = p[:3]; o.rotation_mode = "QUATERNION"; o.rotation_quaternion = Quaternion(p[3:7])
        made += 1
    for fa in meta.get("forearms", []):                     # forearm frame: +Z runs up the arm from the hand mount
        name = f"{task}:{fa}"
        if bpy.data.objects.get(name): continue
        e = bpy.data.objects.new(name, None); e.empty_display_size = 0.03; coll.objects.link(e); e.parent = anc; e.matrix_parent_inverse = Matrix.Identity(4)
        cylinder(name + "_arm", 0.036, 0.34, (0, 0, 0.2), mats["housing"], coll, parent=e)
        cylinder(name + "_cuff", 0.041, 0.03, (0, 0, 0.04), mats["hand"], coll, parent=e); made += 3
    if task == "chopsticks" and not bpy.data.objects.get("chopsticks:target_object"):
        v = [(x * 0.01, y * 0.01, w * 0.01) for x in (-1, 1) for y in (-1, 1) for w in (-1, 1)]
        o = add_object("chopsticks:target_object", new_mesh("target", v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], False), None, coll, split=40, parent=anc)
        o.data.materials.append(None); o.material_slots[0].link = "OBJECT"; o.material_slots[0].material = mats["object"]; made += 1
    if task == "typing" and not bpy.data.objects.get("monitor_display") and not bpy.data.objects.get("typing:screen"):
        plane("typing:screen", 0.5, 0.3, (0.095, 0.28, 0.22), (math.radians(90), 0, 0), None, coll, parent=anc); made += 1   # sim +y = away from the typist
    if task == "piano" and not bpy.data.objects.get("piano:notes_panel"):
        plane("piano:notes_panel", 1.25, 0.328, (0.0, 0.312, 0.30), (math.radians(90), 0, 0), None, coll, parent=anc); made += 1
    return task, made


# ------------------------------------------------------------------ office set (desk with monitor for typing, piano across the room)
def build_office(context):
    sc = context.scene; coll = collection(OFFICE)
    if coll.objects: return 0                              # already built: never rebuild over the user's edits
    M = dict(desk=walnut(), metal=principled("dex_black_metal", (0.02, 0.02, 0.022), 0.8, 0.35), wall=principled("dex_wall", (0.80, 0.76, 0.70), 0.0, 0.92),
             floor=floor_oak(), ceramic=principled("dex_ceramic", (0.9, 0.9, 0.88), 0.0, 0.18), screen=principled("dex_screen_off", (0.01, 0.01, 0.012), 0.0, 0.15),
             lacquer=principled("dex_piano_lacquer", (0.008, 0.008, 0.009), 0.0, 0.12), shade=principled("dex_lampshade", (0.95, 0.85, 0.7), 0.0, 0.8, emit=WARM, strength=3.0),
             brass=principled("dex_brass", (0.8, 0.6, 0.3), 1.0, 0.3))
    # desk: 1.8 x 0.9 m, top at Z = 0, against the back wall
    box("desk_top", (1.8, 0.9, 0.035), (-0.2, -0.15, -0.0175), M["desk"], coll)
    for sx in (-1, 1):
        for sy in (-1, 1): box(f"desk_leg_{sx}{sy}", (0.04, 0.04, 0.72), (-0.2 + sx * 0.84, -0.15 + sy * 0.39, -0.395), M["metal"], coll)
    plane("floor", 12, 12, (0, 0.8, FLOOR_Z), (0, 0, 0), M["floor"], coll)
    plane("wall_back", 6, 3, (0, -0.62, FLOOR_Z + 1.5), (math.radians(90), 0, 0), M["wall"], coll)
    plane("wall_far", 6, 3, (0, 2.5, FLOOR_Z + 1.5), (math.radians(90), 0, 0), M["wall"], coll)
    plane("wall_side", 4, 3, (-1.5, 0.9, FLOOR_Z + 1.5), (math.radians(90), 0, math.radians(90)), M["wall"], coll)
    # monitor in front of the typing keyboard, facing the typist (+Y); the typing motion's screen images go on monitor_display
    mx, my = -0.6, -0.5
    box("monitor_foot", (0.24, 0.17, 0.012), (mx, my, 0.006), M["metal"], coll)
    box("monitor_neck", (0.04, 0.03, 0.26), (mx, my - 0.02, 0.14), M["metal"], coll)
    box("monitor_shell", (0.62, 0.035, 0.37), (mx, my, 0.36), M["metal"], coll)
    plane("monitor_display", 0.585, 0.351, (mx, my + 0.0185, 0.36), (math.radians(90), 0, math.radians(180)), M["screen"], coll)
    cylinder("mug", 0.04, 0.095, (0.5, -0.45, 0.0475), M["ceramic"], coll)
    # upright piano across the room, built around the piano anchor (moves with it)
    pa = anchor("piano")
    box("piano_cabinet", (1.42, 0.30, 1.30), (0, 0.47, FLOOR_Z - pa.location.z + 0.65), M["lacquer"], coll, parent=pa)
    box("piano_keybed", (1.34, 0.36, 0.06), (0, 0.10, -0.045), M["lacquer"], coll, parent=pa)
    for sx in (-1, 1):
        box(f"piano_cheek_{sx}", (0.05, 0.42, 0.14), (sx * 0.695, 0.12, 0.02), M["lacquer"], coll, parent=pa)
        box(f"piano_leg_{sx}", (0.06, 0.06, 0.68), (sx * 0.62, -0.02, -0.42), M["lacquer"], coll, parent=pa)
    box("piano_fallboard", (1.34, 0.02, 0.08), (0, 0.325, 0.06), M["lacquer"], coll, parent=pa)
    # warm 3000 K lighting: pendant over the desk, floor lamp by the piano, a piano lamp; dim window fill on the side wall
    warm_light("pendant_desk", "AREA", 160, (-0.3, -0.1, 1.0), (0, 0, 0), coll, size=0.6)
    warm_light("piano_lamp", "AREA", 45, (-0.2, 1.95, 0.55), (math.radians(-35), 0, 0), coll, size=0.35)
    lamp_x, lamp_y = 0.75, 1.9
    cylinder("floor_lamp_pole", 0.012, 1.45, (lamp_x, lamp_y, FLOOR_Z + 0.725), M["brass"], coll)
    cylinder("floor_lamp_shade", 0.16, 0.24, (lamp_x, lamp_y, FLOOR_Z + 1.5), M["shade"], coll)
    warm_light("floor_lamp", "POINT", 90, (lamp_x, lamp_y, FLOOR_Z + 1.45), (0, 0, 0), coll)
    warm_light("window_fill", "AREA", 25, (-1.45, 0.9, 0.6), (0, math.radians(-90), 0), coll, size=1.2, kelvin=6500)
    if sc.world is None: sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True; bg = sc.world.node_tree.nodes.get("Background")
    if bg: bg.inputs["Color"].default_value = (0.35, 0.25, 0.18, 1); bg.inputs["Strength"].default_value = 0.08
    # one camera per task; imports switch to the task's camera (option)
    cam("dex_cam_chopsticks", (0.0, 0.0, 0.07), 215, -16, 0.62, coll)
    cam("dex_cam_typing", (-0.6, -0.33, 0.14), 250, -28, 0.75, coll)       # over the typist's right shoulder, toward the monitor
    cam("dex_cam_piano", (-0.2, 1.9, 0.12), 90, -24, 1.15, coll)          # from the player's side, keys and notes panel in view
    sc.camera = bpy.data.objects["dex_cam_chopsticks"]
    render_setup(context)
    return len(coll.objects)


def cam(name, target, az_deg, el_deg, dist, coll):
    t = Vector(target); az, el = math.radians(az_deg), math.radians(el_deg)
    fwd = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    aim = bpy.data.objects.new(name + "_target", None); coll.objects.link(aim); aim.location = t
    cd = bpy.data.cameras.new(name); cd.lens = 40; cd.dof.use_dof = True; cd.dof.focus_object = aim; cd.dof.aperture_fstop = 4.0
    o = bpy.data.objects.new(name, cd); coll.objects.link(o); o.location = t - dist * fwd
    tr = o.constraints.new("TRACK_TO"); tr.target = aim; tr.track_axis = "TRACK_NEGATIVE_Z"; tr.up_axis = "UP_Y"


def render_setup(context):
    sc = context.scene
    sc.render.engine = "CYCLES"; sc.cycles.samples = 128; sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    try:
        prefs = context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind; prefs.get_devices()
                if any(dv.type != "CPU" for dv in prefs.devices):
                    for dv in prefs.devices: dv.use = dv.type != "CPU"
                    sc.cycles.device = "GPU"; break
            except TypeError: continue
    except KeyError: pass
    for vt in ("AgX", "Filmic"):
        try: sc.view_settings.view_transform = vt; break
        except TypeError: continue


def walnut():
    if bpy.data.materials.get("dex_walnut"): return bpy.data.materials["dex_walnut"]
    return wood("dex_walnut", (0.07, 0.035, 0.018), (0.30, 0.16, 0.075), (1.0, 9.0, 1.0))


def floor_oak():
    if bpy.data.materials.get("dex_oak_floor"): return bpy.data.materials["dex_oak_floor"]
    return wood("dex_oak_floor", (0.20, 0.12, 0.06), (0.45, 0.30, 0.16), (1.0, 3.0, 1.0), rough=0.55)


def wood(name, dark, light, stretch, rough=0.42):
    m = principled(name, light, rough=rough); nt = m.node_tree; n = nt.nodes
    tc, mp, wv, nz = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMapping"), n.new("ShaderNodeTexWave"), n.new("ShaderNodeTexNoise")
    add = n.new("ShaderNodeMath"); add.operation = "ADD"; cr = n.new("ShaderNodeValToRGB")
    mp.inputs["Scale"].default_value = stretch
    wv.inputs["Scale"].default_value = 3.0; wv.inputs["Distortion"].default_value = 7.0; wv.inputs["Detail"].default_value = 4.0
    nz.inputs["Scale"].default_value = 40.0
    cr.color_ramp.elements[0].color = (*dark, 1); cr.color_ramp.elements[1].color = (*light, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], add.inputs[0]); nt.links.new(nz.outputs["Fac"], add.inputs[1])
    nt.links.new(add.outputs["Value"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], n.get("Principled BSDF").inputs["Base Color"])
    return m


# ------------------------------------------------------------------ motion import
def swap_target_mesh(o, verts, faces, kind):
    slots = [(s.link, s.material) for s in o.material_slots]; old = o.data
    me = new_mesh("target_" + kind, verts, faces, smooth=kind != "cube")
    for link, mat in slots: me.materials.append(mat if link == "DATA" else None)
    o.data = me
    for s, (link, mat) in zip(o.material_slots, slots):
        s.link = link
        if link == "OBJECT": s.material = mat
    if old.users == 0: bpy.data.meshes.remove(old)


def apply_sequence(seq, base_dir, start):
    """show an exported image sequence (one PNG per frame) on a display surface, as an emissive screen"""
    alias = {"monitor_screen": "monitor_display"}                 # files exported before the rename
    target = next((bpy.data.objects.get(n) for n in (seq["target"], alias.get(seq["target"], ""), seq["fallback"]) if bpy.data.objects.get(n)), None)
    if target is None: return None
    first = os.path.join(base_dir, seq["dir"], "00001.png")
    img = bpy.data.images.load(first, check_existing=True); img.source = "SEQUENCE"
    name = "dex_display_" + target.name.replace(":", "_"); m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.name = "dex_seq"; em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Strength"].default_value = 1.6
        nt.links.new(tex.outputs["Color"], em.inputs["Color"]); nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    tex = m.node_tree.nodes["dex_seq"]; tex.image = img
    iu = tex.image_user; iu.frame_duration = seq["frames"]; iu.frame_start = start; iu.frame_offset = 0; iu.use_auto_refresh = True; iu.use_cyclic = False
    if not target.material_slots: target.data.materials.append(None)
    target.material_slots[0].link = "OBJECT"; target.material_slots[0].material = m
    return target.name


def import_motion(path, context, start=1, set_range=True, switch_camera=True):
    mot = json.load(open(path))
    if mot.get("format") != FORMAT: raise ValueError(f"not a {FORMAT} file (re-export with the current src/export_blender.py)")
    task = mot["task"]; base = os.path.dirname(path)
    missing = [k for k in mot["tracks"] if not bpy.data.objects.get(f"{task}:{k}")]
    if missing:                                            # first import of this task: build its rig from rig_<task>.npz beside the motion
        rig = os.path.join(base, f"rig_{task}.npz")
        if not os.path.exists(rig): raise FileNotFoundError(f"{task} rig parts missing ({missing[0]}...) and no rig_{task}.npz next to the motion file")
        build_rig(rig, context)
    t = mot.get("target_object"); tgt = bpy.data.objects.get("chopsticks:target_object")
    if t and tgt is not None: swap_target_mesh(tgt, t["verts"], t["faces"], t["type"])
    for k, track in mot["tracks"].items():
        o = bpy.data.objects.get(f"{task}:{k}")
        if o is None: continue
        o.animation_data_clear(); o.rotation_mode = "QUATERNION"
        for i, p in enumerate(track):
            o.location = p[:3]; o.rotation_quaternion = Quaternion(p[3:7])
            o.keyframe_insert("location", frame=start + i); o.keyframe_insert("rotation_quaternion", frame=start + i)
    # key light-up: object colour steps (a key at the frame before each change holds the old colour, so values never blend)
    for o in bpy.data.objects:
        if o.name.startswith(task + ":key"): o.color = (0, 0, 0, 0); o.keyframe_insert("color", frame=start)
    for k, changes in mot.get("colors", {}).items():
        o = bpy.data.objects.get(f"{task}:{k}")
        if o is None: continue
        prev = (0, 0, 0, 0)
        for c in changes:
            f = start + c[0]
            if c[0] > 0: o.color = prev; o.keyframe_insert("color", frame=f - 1)
            o.color = tuple(c[1:5]); o.keyframe_insert("color", frame=f); prev = tuple(c[1:5])
    shown = [apply_sequence(s, base, start) for s in mot.get("sequences", [])]
    sc = context.scene
    if set_range:
        sc.render.fps = int(mot["fps"]); sc.render.fps_base = 1.0; sc.frame_start = start; sc.frame_end = start + mot["frames"] - 1
    if switch_camera and bpy.data.objects.get(f"dex_cam_{task}"): sc.camera = bpy.data.objects[f"dex_cam_{task}"]
    sc.frame_set(start); ep = mot["episode"]
    keys = ("object", "success", "lift_cm", "prompt", "correct", "wrong", "piece", "f1")
    sc["dex_motion"] = f"{os.path.basename(path)} ({task}): " + ", ".join(f"{k} {ep[k]}" for k in keys if k in ep)
    return mot, [s for s in shown if s]


# ------------------------------------------------------------------ operators and UI
class DEX_OT_build_rig(bpy.types.Operator, ImportHelper):
    bl_idname = "dexterity.build_rig"; bl_label = "Build rig"; bl_description = "Create a task's parts (hands, keys, chopsticks...) from rig_<task>.npz"
    filename_ext = ".npz"; filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})
    def execute(self, context):
        task, n = build_rig(self.filepath, context); self.report({"INFO"}, f"{task} rig: {n} objects created (existing parts kept)"); return {"FINISHED"}


class DEX_OT_build_office(bpy.types.Operator):
    bl_idname = "dexterity.build_office"; bl_label = "Build office set"; bl_description = "Desk with monitor, upright piano across the room, warm 3000 K lamps, cameras, Cycles (once)"
    def execute(self, context):
        n = build_office(context); self.report({"INFO"}, f"office set: {n} objects" if n else "office set already exists: left untouched"); return {"FINISHED"}


class DEX_OT_import_motion(bpy.types.Operator, ImportHelper):
    bl_idname = "dexterity.import_motion"; bl_label = "Import Dexterity motion"; bl_description = "Keyframe a task's rig from a .motion.json episode"
    filename_ext = ".json"; filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    start_frame: IntProperty(name="Start frame", default=1, min=0)
    set_range: BoolProperty(name="Set frame range and fps", default=True)
    switch_camera: BoolProperty(name="Switch to the task's camera", default=True)
    def execute(self, context):
        try: mot, shown = import_motion(self.filepath, context, self.start_frame, self.set_range, self.switch_camera)
        except Exception as ex: self.report({"ERROR"}, str(ex)); return {"CANCELLED"}
        self.report({"INFO"}, context.scene["dex_motion"] + (f"; display: {', '.join(shown)}" if shown else "")); return {"FINISHED"}


class DEX_PT_panel(bpy.types.Panel):
    bl_label = "Dexterity RL"; bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "Dexterity"
    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator(DEX_OT_build_office.bl_idname, icon="HOME")
        col.operator(DEX_OT_build_rig.bl_idname, icon="OUTLINER_OB_ARMATURE")
        col.separator(); col.operator(DEX_OT_import_motion.bl_idname, icon="IMPORT")
        if "dex_motion" in context.scene:
            for line in [str(context.scene["dex_motion"])[i:i + 48] for i in range(0, min(len(str(context.scene["dex_motion"])), 144), 48)]: self.layout.label(text=line)


def menu_import(self, context): self.layout.operator(DEX_OT_import_motion.bl_idname, text="Dexterity motion (.json)")


CLASSES = (DEX_OT_build_rig, DEX_OT_build_office, DEX_OT_import_motion, DEX_PT_panel)


def register():
    for c in CLASSES:
        try: bpy.utils.unregister_class(c)                  # running the file twice (or with the add-on installed) re-registers cleanly
        except Exception: pass
        bpy.utils.register_class(c)
    try: bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    except ValueError: pass
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)


# ------------------------------------------------------------------ "Run Script" from the Text editor: set everything up in one go
def script_folder():
    """the kit folder: next to this script (Text editor or blender --python), else next to the saved .blend"""
    cands = []
    try: cands.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError: pass
    cands += [os.path.dirname(bpy.path.abspath(t.filepath)) for t in bpy.data.texts if t.filepath and "dexterity" in t.name.lower()]
    cands += [os.path.dirname(bpy.path.abspath(t.filepath)) for t in bpy.data.texts if t.filepath]
    cands.append(bpy.path.abspath("//"))
    for c in cands:
        if c and any(f.startswith("rig_") and f.endswith(".npz") for f in os.listdir(c) if os.path.isfile(os.path.join(c, f))): return c
    return None


def run_as_script():
    """office set + every rig_<task>.npz in the kit folder + every sample motion (each task animates its own parts, so all
    three play at once); the chopstick camera is made active.  Prints and pops up a summary (errors included)."""
    ctx = bpy.context; log = []
    register(); log.append("add-on registered: sidebar (N) > Dexterity, File > Import > Dexterity motion")
    folder = script_folder()
    if folder is None:
        log.append("no rig_*.npz found next to this script: open dexterity_addon.py from the unzipped kit folder"); return log
    log.append(f"kit folder: {folder}")
    n = build_office(ctx); log.append(f"office set: {n} objects" if n else "office set: already there, left untouched")
    for f in sorted(os.listdir(folder)):
        if f.startswith("rig_") and f.endswith(".npz"):
            task, k = build_rig(os.path.join(folder, f), ctx); log.append(f"{task} rig: {k} new objects")
    longest = 0
    for f in sorted(os.listdir(folder)):
        if f.endswith(".motion.json"):
            mot, shown = import_motion(os.path.join(folder, f), ctx, 1, set_range=False, switch_camera=False)
            longest = max(longest, mot["frames"]); log.append(f"imported {f}: {mot['task']}, {mot['frames']} frames at {mot['fps']} fps" + (f", display {', '.join(shown)}" if shown else ""))
    sc = ctx.scene
    if longest:
        sc.render.fps = 25; sc.render.fps_base = 1.0; sc.frame_start, sc.frame_end = 1, longest; sc.frame_set(1)
    if bpy.data.objects.get("dex_cam_chopsticks"): sc.camera = bpy.data.objects["dex_cam_chopsticks"]
    log.append("cameras: dex_cam_chopsticks (active), dex_cam_typing, dex_cam_piano. Note: typing runs at 50 fps, chopsticks/piano at 25 fps;"
               " import one demo at a time from the sidebar to get its exact frame rate.")
    return log


if __name__ == "__main__":
    import traceback
    try: lines = run_as_script(); icon = "INFO"
    except Exception:
        lines = ["Dexterity setup failed:"] + traceback.format_exc().strip().splitlines()[-6:]; icon = "ERROR"
    for ln in lines: print("[dexterity]", ln)
    def draw(self, context):
        for ln in lines: self.layout.label(text=ln[:110])
    try: bpy.context.window_manager.popup_menu(draw, title="Dexterity RL setup", icon=icon)
    except Exception: pass
