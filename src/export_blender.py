"""Export one simulated episode for rendering in Blender.

Runs a policy for one episode and writes a self-contained folder (and a .zip of it):
  meshes.npz      vertices/faces of every visible mesh (hand visual meshes, chopsticks, the object), in metres, Z up
  anim.json       per frame (25 fps): world position + quaternion (w, x, y, z) of every exported geom, the wrist pose,
                  plus geom list with material class, the workspace centre and the episode outcome
  office_scene.py Blender script: builds the animated hand on an office desk with lighting and a camera (blender/office_scene.py)
  README.txt      how to open it

usage: python src/export_blender.py --ckpt runs/abl_C_textbook_fixed/teacher_last.pt --obj cube --seed 7 --out runs/blender/C_cube
"""
import os, sys, json, argparse, shutil, numpy as np, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, env as E
from ppo import ActorCritic

G = mujoco.mjtGeom


def tess(gtype, size, n=32):
    """Triangle mesh for MuJoCo primitives in the geom frame."""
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
            th = np.pi * i / rings; z = np.cos(th); off = hh if i <= rings // 2 else -hh
            for j in range(n):
                ph = 2 * np.pi * j / n
                p = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), z]) * sc; p[2] += off; verts.append(p)
        f = []
        for i in range(rings):
            for j in range(n):
                a, b = i * n + j, i * n + (j + 1) % n; c, d = a + n, b + n
                f += [[a, c, b], [b, c, d]]
        return np.array(verts), np.array(f)
    if gtype == G.mjGEOM_CYLINDER:
        r, hh = size[0], size[1]; ang = 2 * np.pi * np.arange(n) / n
        ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
        v = np.vstack([np.c_[ring, np.full(n, -hh)], np.c_[ring, np.full(n, hh)], [[0, 0, -hh], [0, 0, hh]]])
        f = []
        for j in range(n):
            k = (j + 1) % n
            f += [[j, k, n + k], [j, n + k, n + j], [2 * n, k, j], [2 * n + 1, n + j, n + k]]
        return v, np.array(f)
    raise ValueError(f"unsupported geom type {gtype}")


def main(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    kw = dict(ck.get("env_kw") or {})
    if a.obj_set: kw["obj_set"] = a.obj_set
    e = E.ChopstickEnv(seed=a.seed, **kw); e.spawn_r = 0.02; e.obj_types = [a.obj]
    e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(a.obj) + a.seed)
    o = e.reset(); m, d = e.m, e.d
    # what to export: Wuji visual meshes (group 1), both chopsticks, the active object
    obj_geom = e.objs[e.obj][3]
    sel = []
    for g in range(m.ngeom):
        body = m.body(m.geom_bodyid[g]).name
        if body.startswith("r_") and m.geom_group[g] == 1 and m.geom_type[g] == G.mjGEOM_MESH:
            cls = "housing" if any(k in body for k in ("mount", "wrist", "palm")) else "hand"
            sel.append((g, cls))
        elif m.geom(g).name in ("cs_upper_geom", "cs_lower_geom"): sel.append((g, "stick"))
        elif g == obj_geom: sel.append((g, "object"))
    meshes, geoms = {}, []
    for g, cls in sel:
        if m.geom_type[g] == G.mjGEOM_MESH:
            mid = m.geom_dataid[g]; key = f"mesh{mid}"
            if key not in meshes:
                va, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; fa, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
                meshes[key] = (m.mesh_vert[va:va + nv].astype(np.float32), m.mesh_face[fa:fa + nf].astype(np.int32))
        else:
            key = f"prim{g}"; v, f = tess(m.geom_type[g], m.geom_size[g]); meshes[key] = (v.astype(np.float32), f.astype(np.int32))
        geoms.append(dict(name=m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}_{g}", mesh=key, cls=cls))
    wid = m.body("wrist_r3").id; q = np.zeros(4)

    def pose(pos, mat):
        mujoco.mju_mat2Quat(q, mat.flatten()); return [round(float(x), 6) for x in (*pos, *q)]

    frames, wrist = [], []
    def record():
        frames.append([pose(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)) for g, _ in sel]); wrist.append(pose(d.xpos[wid], d.xmat[wid].reshape(3, 3)))
    record(); done = False; info = {}; lift = 0.0
    while not done:
        with torch.no_grad(): act = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        o, r, done, info = e.step(act); record()
        lift = max(lift, float(d.xpos[e.objs[e.obj][0]][2] - e.obj_rest))
    for _ in range(25): frames.append(frames[-1]); wrist.append(wrist[-1])      # hold the last pose 1 s
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "meshes.npz"), **{f"{k}_v": v for k, (v, f) in meshes.items()}, **{f"{k}_f": f for k, (v, f) in meshes.items()})
    json.dump(dict(fps=round(1 / E.CTRL_DT), geoms=geoms, frames=frames, wrist=wrist, workspace=[float(x) for x in scene.WS], table_z=float(scene.TABLE_Z),
                   episode=dict(ckpt=os.path.relpath(a.ckpt, scene.ROOT), env=kw, object=a.obj, seed=a.seed, success=bool(info.get("success", 0)), lift_cm=round(100 * lift, 1))),
              open(os.path.join(a.out, "anim.json"), "w"))
    shutil.copy(os.path.join(scene.ROOT, "blender", "office_scene.py"), os.path.join(a.out, "office_scene.py"))
    with open(os.path.join(a.out, "README.txt"), "w") as f:
        f.write(README.format(n=len(frames), fps=round(1 / E.CTRL_DT), obj=a.obj, ok="success" if info.get("success") else "fail"))
    z = shutil.make_archive(a.out, "zip", os.path.dirname(a.out), os.path.basename(a.out))
    print(f"exported {len(geoms)} geoms, {len(meshes)} meshes, {len(frames)} frames ({'success' if info.get('success') else 'fail'}, lift {100 * lift:.1f} cm) -> {z}")


README = """Chopstick hand episode for Blender ({n} frames at {fps} fps, object: {obj}, outcome: {ok})

Open in Blender 3.6 or newer:
  1. Unzip this folder anywhere.
  2. Blender > Scripting tab > Open > office_scene.py > Run Script   (or:  blender --python office_scene.py)
  3. The script builds the animated hand, chopsticks and object on an office desk with lights and a camera.
  4. Render > Render Animation (Cycles; frames are written to render/ next to this file).
Everything is in metres with Z up; the desk top is at Z = 0.  Edit the CONFIG block at the top of office_scene.py
to change colours, samples, resolution or the camera.
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--obj", default="cube"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--obj_set", default=""); ap.add_argument("--out", required=True)
    main(ap.parse_args())
