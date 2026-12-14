"""Dexterity RL motion: Blender add-on for rendering simulated Wuji-hand episodes in your own scene.

Install: Edit > Preferences > Add-ons > Install from Disk > this file, then enable it.
  Sidebar (N) > Dexterity:  Build hand rig (rig.npz), Build office set, Import motion.
  File > Import > Dexterity motion (.json).
Importing a motion only rewrites keyframes of the rig parts' location/rotation, swaps target_object's mesh for the
episode's object (keeping the object's material), and sets fps + frame range.  Materials, lights, cameras, props and
render settings you changed are left alone, so the hand moves identically however the scene is dressed.
"""
bl_info = {"name": "Dexterity RL motion", "author": "dexterity_rl", "version": (1, 0, 0), "blender": (3, 6, 0),
           "location": "File > Import > Dexterity motion; 3D View > Sidebar > Dexterity", "category": "Import-Export",
           "description": "Build the Wuji hand rig and an office set; import simulated episodes as keyframes"}

import bpy, json, math, os
import numpy as np
from mathutils import Quaternion, Vector
from bpy.props import StringProperty, IntProperty, BoolProperty
from bpy_extras.io_utils import ImportHelper

RIG, OFFICE, FORMAT = "Dexterity Rig", "Office Set", "dexterity-motion/1"
DEFAULT_WS = (-0.04, 0.11, 0.0)


# ------------------------------------------------------------------ helpers
def collection(name):
    c = bpy.data.collections.get(name)
    if c is None: c = bpy.data.collections.new(name)
    if c.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(c)
    return c


def principled(name, color, metal=0.0, rough=0.5, emit=None, strength=0.0):
    m = bpy.data.materials.get(name)
    if m: return m                                          # never overwrite a material the user may have edited
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = rough
    if emit is not None:
        for k in ("Emission Color", "Emission"):
            if k in b.inputs: b.inputs[k].default_value = (*emit, 1); break
        if "Emission Strength" in b.inputs: b.inputs["Emission Strength"].default_value = strength
    return m


def walnut():
    if bpy.data.materials.get("dex_walnut"): return bpy.data.materials["dex_walnut"]
    m = principled("dex_walnut", (0.2, 0.1, 0.05), rough=0.42); nt = m.node_tree; n = nt.nodes
    tc, mp, wv, nz = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeMapping"), n.new("ShaderNodeTexWave"), n.new("ShaderNodeTexNoise")
    add = n.new("ShaderNodeMath"); add.operation = "ADD"; cr = n.new("ShaderNodeValToRGB")
    mp.inputs["Scale"].default_value = (1.0, 9.0, 1.0)
    wv.inputs["Scale"].default_value = 3.0; wv.inputs["Distortion"].default_value = 7.0; wv.inputs["Detail"].default_value = 4.0
    nz.inputs["Scale"].default_value = 40.0
    cr.color_ramp.elements[0].color = (0.07, 0.035, 0.018, 1); cr.color_ramp.elements[1].color = (0.30, 0.16, 0.075, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], add.inputs[0]); nt.links.new(nz.outputs["Fac"], add.inputs[1])
    nt.links.new(add.outputs["Value"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], n.get("Principled BSDF").inputs["Base Color"])
    return m


def rig_materials():
    return dict(hand=principled("dex_hand_blue", (0.10, 0.27, 0.68), 0.75, 0.30), housing=principled("dex_housing", (0.025, 0.025, 0.03), 0.3, 0.45),
                stick=principled("dex_bamboo", (0.76, 0.58, 0.35), 0.0, 0.55), object=principled("dex_object", (0.78, 0.05, 0.04), 0.0, 0.32))


def new_mesh(name, verts, faces, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces]); me.update()
    if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def mesh_object(name, me, mat, coll, split=30):
    o = bpy.data.objects.new(name, me); coll.objects.link(o)
    if mat: me.materials.append(mat)
    if split:
        md = o.modifiers.new("dex_smooth", "EDGE_SPLIT"); md.split_angle = math.radians(split)
    return o


def box(name, size, loc, mat, coll, bevel=True):
    sx, sy, sz = (s / 2 for s in size)
    v = [(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = mesh_object(name, new_mesh(name, v, f, smooth=False), mat, coll, split=0); o.location = loc
    if bevel:
        bv = o.modifiers.new("bevel", "BEVEL"); bv.width = min(size) * 0.08; bv.segments = 3
    return o


def cylinder(name, r, h, loc, mat, coll, n=48):
    a = [2 * math.pi * i / n for i in range(n)]
    v = [(r * math.cos(t), r * math.sin(t), -h / 2) for t in a] + [(r * math.cos(t), r * math.sin(t), h / 2) for t in a]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    o = mesh_object(name, new_mesh(name, v, f), mat, coll, split=40); o.location = loc
    return o


def plane(name, w, h, loc, rot, mat, coll):
    v = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)]
    o = mesh_object(name, new_mesh(name, v, [(0, 1, 2, 3)], smooth=False), mat, coll, split=0); o.location = loc; o.rotation_euler = rot
    return o


def workspace(scene):
    return Vector(scene.get("dex_workspace", DEFAULT_WS))


# ------------------------------------------------------------------ rig
def build_rig(path, context):
    z = np.load(path); coll = collection(RIG); mats = rig_materials(); made = 0
    names = sorted({k.split("|")[0] for k in z.files if "|" in k})
    for n in names:
        if bpy.data.objects.get(n): continue                # keep the user's existing (possibly restyled) part
        cls = str(z[n + "|cls"]); me = new_mesh(n, z[n + "|v"], z[n + "|f"])
        mesh_object(n, me, mats[cls], coll); made += 1
    if not bpy.data.objects.get("target_object"):
        v = [(x * 0.01, y * 0.01, zz * 0.01) for x in (-1, 1) for y in (-1, 1) for zz in (-1, 1)]
        o = mesh_object("target_object", new_mesh("target_object", v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], False), None, coll, split=40)
        o.data.materials.append(None); o.material_slots[0].link = "OBJECT"; o.material_slots[0].material = mats["object"]   # survives mesh swaps
        made += 1
    if not bpy.data.objects.get("wrist"):                   # wrist frame: fingers point along its -Z, so the forearm runs along +Z
        w = bpy.data.objects.new("wrist", None); w.empty_display_size = 0.03; coll.objects.link(w)
        arm = cylinder("forearm", 0.036, 0.34, (0, 0, 0.19), mats["housing"], coll); arm.parent = w
        cuff = cylinder("forearm_cuff", 0.041, 0.03, (0, 0, 0.035), mats["hand"], coll); cuff.parent = w
        made += 3
    if "workspace" in z.files: context.scene["dex_workspace"] = [float(x) for x in z["workspace"]]
    return made


# ------------------------------------------------------------------ office set
def build_office(context):
    sc = context.scene; WS = workspace(sc); coll = collection(OFFICE)
    if coll.objects: return 0                              # already built: never rebuild over the user's edits
    M = dict(desk=walnut(), metal=principled("dex_black_metal", (0.02, 0.02, 0.022), 0.8, 0.35), wall=principled("dex_wall", (0.82, 0.81, 0.78), 0.0, 0.92),
             floor=principled("dex_floor", (0.33, 0.30, 0.27), 0.0, 0.65), keys=principled("dex_keys", (0.12, 0.12, 0.13), 0.0, 0.55),
             screen=principled("dex_screen", (0.01, 0.01, 0.012), 0.0, 0.2, emit=(0.25, 0.42, 0.75), strength=1.5),
             ceramic=principled("dex_ceramic", (0.9, 0.9, 0.88), 0.0, 0.18), window=principled("dex_window", (1, 1, 1), 0.0, 1.0, emit=(1.0, 0.97, 0.92), strength=6.0))
    box("desk_top", (1.6, 0.8, 0.035), (WS.x + 0.1, WS.y - 0.05, WS.z - 0.0175), M["desk"], coll)
    for sx in (-1, 1):
        for sy in (-1, 1): box(f"desk_leg_{sx}{sy}", (0.04, 0.04, 0.72), (WS.x + 0.1 + sx * 0.74, WS.y - 0.05 + sy * 0.34, WS.z - 0.395), M["metal"], coll)
    plane("floor", 10, 10, (WS.x, WS.y, WS.z - 0.755), (0, 0, 0), M["floor"], coll)
    plane("wall_back", 6, 3, (WS.x, WS.y - 0.55, WS.z + 0.75), (math.radians(90), 0, 0), M["wall"], coll)
    plane("wall_side", 6, 3, (WS.x - 1.1, WS.y, WS.z + 0.75), (math.radians(90), 0, math.radians(90)), M["wall"], coll)
    plane("window", 0.9, 0.7, (WS.x + 0.35, WS.y - 0.545, WS.z + 0.75), (math.radians(90), 0, 0), M["window"], coll)
    mx, my = WS.x - 0.32, WS.y - 0.33
    box("monitor_foot", (0.22, 0.16, 0.012), (mx, my, WS.z + 0.006), M["metal"], coll)
    box("monitor_neck", (0.04, 0.03, 0.28), (mx, my - 0.03, WS.z + 0.15), M["metal"], coll)
    box("monitor_shell", (0.6, 0.03, 0.36), (mx, my - 0.02, WS.z + 0.36), M["metal"], coll)
    box("monitor_screen", (0.57, 0.004, 0.33), (mx, my - 0.002, WS.z + 0.36), M["screen"], coll, bevel=False)
    box("keyboard", (0.44, 0.14, 0.022), (WS.x - 0.42, WS.y + 0.02, WS.z + 0.011), M["keys"], coll)
    cylinder("mug", 0.04, 0.095, (WS.x + 0.42, WS.y - 0.28, WS.z + 0.0475), M["ceramic"], coll)

    def light(name, energy, loc, rot, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA"); ld.energy = energy; ld.size = size; ld.color = color
        o = bpy.data.objects.new(name, ld); coll.objects.link(o); o.location = loc; o.rotation_euler = rot
    light("window_light", 220, (WS.x + 0.35, WS.y - 0.5, WS.z + 0.75), (math.radians(-90), 0, 0), 0.9, (1.0, 0.97, 0.92))
    light("ceiling_key", 120, (WS.x + 0.25, WS.y + 0.25, WS.z + 1.2), (math.radians(-15), math.radians(10), 0), 1.2, (1.0, 0.95, 0.88))
    light("rim", 40, (WS.x - 0.6, WS.y + 0.6, WS.z + 0.5), (math.radians(60), 0, math.radians(-135)), 0.5)
    if sc.world is None: sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True; bg = sc.world.node_tree.nodes.get("Background")
    if bg: bg.inputs["Color"].default_value = (0.55, 0.6, 0.66, 1); bg.inputs["Strength"].default_value = 0.35
    # camera: the MuJoCo hero view (azimuth 215 deg, elevation -16 deg, 0.62 m from the work area)
    target = WS + Vector((0, 0, 0.07)); az, el, dist = math.radians(215), math.radians(-16), 0.62
    fwd = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    aim = bpy.data.objects.new("camera_target", None); coll.objects.link(aim); aim.location = target
    cd = bpy.data.cameras.new("demo_camera"); cd.lens = 50; cd.dof.use_dof = True; cd.dof.focus_object = aim; cd.dof.aperture_fstop = 4.0
    cam = bpy.data.objects.new("demo_camera", cd); coll.objects.link(cam); cam.location = target - dist * fwd
    tr = cam.constraints.new("TRACK_TO"); tr.target = aim; tr.track_axis = "TRACK_NEGATIVE_Z"; tr.up_axis = "UP_Y"
    sc.camera = cam
    # render: Cycles on the GPU (OptiX on RTX cards), denoised, 1080p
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
    return len(coll.objects)


# ------------------------------------------------------------------ motion import
def swap_target_mesh(o, verts, faces, kind):
    slots = [(s.link, s.material) for s in o.material_slots]
    old = o.data; me = new_mesh("target_" + kind, verts, faces, smooth=kind != "cube")
    for link, mat in slots: me.materials.append(mat if link == "DATA" else None)
    o.data = me
    for s, (link, mat) in zip(o.material_slots, slots):
        s.link = link
        if link == "OBJECT": s.material = mat
    if old.users == 0: bpy.data.meshes.remove(old)


def import_motion(path, context, start=1, set_range=True):
    mot = json.load(open(path))
    if mot.get("format") != FORMAT: raise ValueError(f"not a {FORMAT} file")
    missing = [k for k in mot["tracks"] if k != "target_object" and not bpy.data.objects.get(k)]
    if missing:                                            # first import into an empty file: build the rig from rig.npz beside the motion
        rig = os.path.join(os.path.dirname(path), "rig.npz")
        if not os.path.exists(rig): raise FileNotFoundError(f"rig parts missing ({missing[0]}...) and no rig.npz next to the motion file")
        build_rig(rig, context)
    t = mot["target_object"]; tgt = bpy.data.objects.get("target_object")
    if tgt is not None: swap_target_mesh(tgt, t["verts"], t["faces"], t["type"])
    for name, track in mot["tracks"].items():
        o = bpy.data.objects.get(name)
        if o is None: continue
        if o.animation_data: o.animation_data.action = None
        o.rotation_mode = "QUATERNION"
        for i, p in enumerate(track):
            o.location = p[:3]; o.rotation_quaternion = Quaternion(p[3:7])
            o.keyframe_insert("location", frame=start + i); o.keyframe_insert("rotation_quaternion", frame=start + i)
    sc = context.scene
    if set_range:
        sc.render.fps = int(mot["fps"]); sc.render.fps_base = 1.0; sc.frame_start = start; sc.frame_end = start + mot["frames"] - 1
    sc.frame_set(start); ep = mot["episode"]
    sc["dex_motion"] = f"{os.path.basename(path)}: {ep['object']}, {'success' if ep['success'] else 'fail'}, lift {ep['lift_cm']} cm, {mot['frames']} frames"
    return mot


# ------------------------------------------------------------------ operators and UI
class DEX_OT_build_rig(bpy.types.Operator, ImportHelper):
    bl_idname = "dexterity.build_rig"; bl_label = "Build hand rig"; bl_description = "Create the Wuji hand parts, chopsticks, target object and forearm from rig.npz"
    filename_ext = ".npz"; filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})
    def execute(self, context):
        n = build_rig(self.filepath, context); self.report({"INFO"}, f"rig: {n} objects created (existing parts kept)"); return {"FINISHED"}


class DEX_OT_build_office(bpy.types.Operator):
    bl_idname = "dexterity.build_office"; bl_label = "Build office set"; bl_description = "Desk, walls, window light, props, camera and Cycles settings (once)"
    def execute(self, context):
        n = build_office(context); self.report({"INFO"}, f"office set: {n} objects" if n else "office set already exists: left untouched"); return {"FINISHED"}


class DEX_OT_import_motion(bpy.types.Operator, ImportHelper):
    bl_idname = "dexterity.import_motion"; bl_label = "Import Dexterity motion"; bl_description = "Keyframe the rig from a .motion.json episode"
    filename_ext = ".json"; filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    start_frame: IntProperty(name="Start frame", default=1, min=0)
    set_range: BoolProperty(name="Set frame range and fps", default=True)
    def execute(self, context):
        try: mot = import_motion(self.filepath, context, self.start_frame, self.set_range)
        except Exception as ex: self.report({"ERROR"}, str(ex)); return {"CANCELLED"}
        self.report({"INFO"}, context.scene["dex_motion"]); return {"FINISHED"}


class DEX_PT_panel(bpy.types.Panel):
    bl_label = "Dexterity RL"; bl_space_type = "VIEW_3D"; bl_region_type = "UI"; bl_category = "Dexterity"
    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator(DEX_OT_build_rig.bl_idname, icon="OUTLINER_OB_ARMATURE")
        col.operator(DEX_OT_build_office.bl_idname, icon="HOME")
        col.separator(); col.operator(DEX_OT_import_motion.bl_idname, icon="IMPORT")
        if "dex_motion" in context.scene: self.layout.label(text=str(context.scene["dex_motion"])[:60])


def menu_import(self, context): self.layout.operator(DEX_OT_import_motion.bl_idname, text="Dexterity motion (.json)")


CLASSES = (DEX_OT_build_rig, DEX_OT_build_office, DEX_OT_import_motion, DEX_PT_panel)


def register():
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
