"""Export simulated episodes for rendering in Blender (pairs with blender/dexterity_addon.py).

Two kinds of file:
  rig.npz           once: the meshes of the 22 Wuji links (named by link, e.g. r_index_finger_distal) and the chopstick,
                    plus the workspace centre.  The add-on builds the hand from it; you then style it freely in your .blend.
  <name>.motion.json  per demo: per-frame world position + quaternion (w, x, y, z) of every link, both chopsticks, the target
                    object and the wrist, at the policy rate (25 fps), plus the target object's mesh for this episode.
                    Importing it only keyframes object transforms (and swaps the target's mesh), so materials, lights, props
                    and anything else you change in Blender are untouched and the hand moves identically.

usage:
  python src/export_blender.py --ckpt checkpoints/chopsticks/teacher-v6-last.pt --obj pill --seed 7 --name v6_pill
  python src/export_blender.py --kit            # rig.npz + add-on + README + one sample motion, zipped for first-time setup
Files go to runs/blender/.
"""
import os, sys, json, argparse, shutil, numpy as np, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, env as E
from ppo import ActorCritic

G = mujoco.mjtGeom
OUT = os.path.join(scene.ROOT, "runs", "blender")
FORMAT = "dexterity-motion/1"


def tess(gtype, size, n=32):
    """Triangle mesh for a MuJoCo primitive in its geom frame."""
    if gtype == G.mjGEOM_BOX:
        x, y, z = size
        v = np.array([[sx * x, sy * y, sz * z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        return v, np.array(f)
    if gtype in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID):
        r = size[0]; hh = size[1] if gtype == G.mjGEOM_CAPSULE else 0.0
        sc = np.array(size) if gtype == G.mjGEOM_ELLIPSOID else np.array([r, r, r])
        rings, verts = n // 2, []
        for i in range(rings + 1):
            th = np.pi * i / rings; off = hh if i <= rings // 2 else -hh
            for j in range(n):
                ph = 2 * np.pi * j / n
                p = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * sc; p[2] += off; verts.append(p)
        f = []
        for i in range(rings):
            for j in range(n):
                a, b = i * n + j, i * n + (j + 1) % n; f += [[a, a + n, b], [b, a + n, b + n]]
        return np.array(verts), np.array(f)
    if gtype == G.mjGEOM_CYLINDER:
        r, hh = size[0], size[1]; ang = 2 * np.pi * np.arange(n) / n; ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
        v = np.vstack([np.c_[ring, np.full(n, -hh)], np.c_[ring, np.full(n, hh)], [[0, 0, -hh], [0, 0, hh]]]); f = []
        for j in range(n):
            k = (j + 1) % n; f += [[j, k, n + k], [j, n + k, n + j], [2 * n, k, j], [2 * n + 1, n + j, n + k]]
        return v, np.array(f)
    raise ValueError(f"unsupported geom type {gtype}")


def mesh_of(m, g):
    if m.geom_type[g] == G.mjGEOM_MESH:
        i = m.geom_dataid[g]; va, nv, fa, nf = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        return m.mesh_vert[va:va + nv].astype(np.float32), m.mesh_face[fa:fa + nf].astype(np.int32)
    v, f = tess(m.geom_type[g], m.geom_size[g]); return v.astype(np.float32), f.astype(np.int32)


def links(m):
    """name -> geom id for every part the rig animates (Wuji visual meshes named by link, the two chopsticks)."""
    out = {}
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name
        if b.startswith("r_") and m.geom_group[g] == 1 and m.geom_type[g] == G.mjGEOM_MESH: out[b] = g
        elif m.geom(g).name in ("cs_upper_geom", "cs_lower_geom"): out[m.geom(g).name[:-5]] = g
    return out


def export_rig(path):
    m = scene.build().compile(); parts = links(m); arrays = {}
    for name, g in parts.items():
        v, f = mesh_of(m, g); arrays[name + "|v"] = v; arrays[name + "|f"] = f
        b = m.body(m.geom_bodyid[g]).name
        arrays[name + "|cls"] = np.array("stick" if name.startswith("cs_") else ("housing" if any(k in b for k in ("mount", "wrist", "palm")) else "hand"))
    arrays["workspace"] = np.array([*scene.WS[:2], scene.TABLE_Z], np.float32)
    np.savez_compressed(path, **arrays)
    print(f"rig: {len(parts)} parts -> {path}")


def export_motion(ckpt, obj, seed, name, obj_set=""):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    kw = dict(ck.get("env_kw") or {})
    if obj_set: kw["obj_set"] = obj_set
    e = E.ChopstickEnv(seed=seed, **kw); e.spawn_r = 0.02; e.obj_types = [obj]
    e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(obj) + seed)
    o = e.reset(); m, d = e.m, e.d
    parts = links(m); og = e.objs[e.obj][3]; wid = m.body("wrist_r3").id; q = np.zeros(4)
    tracks = {n: [] for n in parts}; tracks["target_object"] = []; tracks["wrist"] = []

    def put(key, pos, mat):
        mujoco.mju_mat2Quat(q, mat.reshape(3, 3).flatten()); qq = q.copy()
        if tracks[key] and np.dot(qq, tracks[key][-1][3:]) < 0: qq = -qq       # keep quaternions continuous (no spins between keys)
        tracks[key].append([round(float(x), 6) for x in (*pos, *qq)])

    def record():
        for n, g in parts.items(): put(n, d.geom_xpos[g], d.geom_xmat[g])
        put("target_object", d.geom_xpos[og], d.geom_xmat[og]); put("wrist", d.xpos[wid], d.xmat[wid])
    record(); done = False; info = {}; lift = 0.0
    while not done:
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        o, r, done, info = e.step(a); record()
        lift = max(lift, float(d.xpos[e.objs[e.obj][0]][2] - e.obj_rest))
    for k in tracks: tracks[k] += [tracks[k][-1]] * 25          # hold the final pose for 1 s
    v, f = mesh_of(m, og)
    mot = dict(format=FORMAT, fps=round(1 / E.CTRL_DT), frames=len(tracks["wrist"]), units="metres, Z up, desk top at Z=0",
               tracks=tracks, target_object=dict(type=e.obj, size_m=[round(float(x), 5) for x in m.geom_size[og]], verts=np.round(v, 6).tolist(), faces=f.tolist()),
               episode=dict(ckpt=os.path.relpath(os.path.abspath(ckpt), scene.ROOT), env=kw, object=obj, seed=seed, success=bool(info.get("success", 0)), lift_cm=round(100 * lift, 1)))
    os.makedirs(OUT, exist_ok=True); path = os.path.join(OUT, name + ".motion.json")
    json.dump(mot, open(path, "w"), separators=(",", ":"))
    print(f"motion: {mot['frames']} frames, {obj}, {'success' if mot['episode']['success'] else 'fail'}, lift {100 * lift:.1f} cm -> {path} ({os.path.getsize(path) / 1e3:.0f} kB)")
    return path


README = """Dexterity RL -> Blender (Windows / any OS, Blender 4.2 or newer; 3.6 should also work)

ONE-TIME SETUP
 1. Unzip this kit somewhere permanent, e.g. C:\\Users\\you\\dexterity_blender.
 2. Blender > Edit > Preferences > Add-ons > (drop-down, top right) Install from Disk... > choose dexterity_addon.py > enable
    "Dexterity RL motion".
 3. In a new file, open the sidebar in the 3D viewport (N) > "Dexterity" tab:
      Build hand rig   pick rig.npz.  Creates collection "Dexterity Rig": 22 hand links, 2 chopsticks, target_object,
                       a wrist empty with a robot forearm.  Every part keeps its own material slot: restyle freely.
      Build office set optional: walnut desk (top at Z=0), walls, window light, monitor, keyboard, mug, camera, Cycles setup.
 4. Save as your own .blend (e.g. office_demo.blend).  Change materials, lighting, props, camera however you like.

EACH DEMO
 5. File > Import > Dexterity motion (.json)  (or the sidebar button) > pick a *.motion.json.
    It replaces the keyframes of the rig parts only (position + rotation), swaps target_object's shape for this episode's
    object (keeping your material), and sets the frame range and fps.  Nothing else in the file is changed.
 6. Render > Render Animation.

Rules that keep motion identical: animate nothing else on the rig parts (their transforms are overwritten on import);
to attach things to the hand, parent them to a part.  Do not rename rig parts.  To replace a link's mesh with a nicer
model, keep the object's origin and orientation (the motion drives the object, not the mesh).
Getting new motion files: they arrive as *.motion.json (about 0.1-0.5 MB each).
"""


def kit():
    os.makedirs(OUT, exist_ok=True); kd = os.path.join(OUT, "dexterity_blender_kit"); os.makedirs(kd, exist_ok=True)
    export_rig(os.path.join(kd, "rig.npz"))
    shutil.copy(os.path.join(scene.ROOT, "blender", "dexterity_addon.py"), kd)
    sample = export_motion(os.path.join(scene.ROOT, "runs/abl_C_textbook_fixed/teacher_last.pt"), "cube", 7, "sample_C_cube")
    shutil.copy(sample, kd)
    open(os.path.join(kd, "README.txt"), "w").write(README)
    z = shutil.make_archive(kd, "zip", OUT, "dexterity_blender_kit"); print("kit ->", z)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--kit", action="store_true"); ap.add_argument("--ckpt"); ap.add_argument("--obj", default="cube")
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--obj_set", default=""); ap.add_argument("--name")
    a = ap.parse_args()
    if a.kit: kit()
    else: export_motion(a.ckpt, a.obj, a.seed, a.name or f"{os.path.basename(os.path.dirname(a.ckpt))}_{a.obj}_s{a.seed}", a.obj_set)
