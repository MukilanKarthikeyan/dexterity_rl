"""Export simulated episodes for rendering in Blender (pairs with blender/dexterity_addon.py). See blender/README.md.

Tasks: chopsticks, typing, piano.  Two kinds of file per task:
  rig_<task>.npz        once: mesh (in its own frame), material class and, for fixed parts, the pose of every visible part
                        (hand links, chopsticks, keycaps, piano keys, keyboard base, piano frame), plus where the task sits in the
                        office.  The add-on builds the parts under an anchor empty you can move.
  <name>.motion.json    per demo (format dexterity-motion/2): per-frame pose of every moving part at the policy rate, key colour
                        changes (piano: queued / hit / wrong; typing: pressed), forearm tracks, and image sequences the add-on
                        maps onto surfaces: typing -> the monitor shows exactly the keys pressed, when pressed; piano -> a
                        falling-notes panel of what the song queues and what the hands press.
Everything Blender needs is computed here; the add-on only consumes it.

usage:
  python src/export_blender.py --kit
  python src/export_blender.py --task chopsticks --ckpt checkpoints/chopsticks/teacher-v6-last.pt --obj pill --seed 7 --name v6_pill
  python src/export_blender.py --task typing --ckpt checkpoints/typing/typing-t3-corpus.pt --prompt "the quick brown fox" --name typing_fox
  python src/export_blender.py --task piano --ckpt checkpoints/pianist/piano-p4-corpus.pt --piece twinkle-right --name piano_twinkle
"""
import os, sys, json, argparse, shutil, numpy as np, torch, mujoco
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene
from ppo import ActorCritic

G = mujoco.mjtGeom
OUT = os.path.join(scene.ROOT, "runs", "blender")
FORMAT = "dexterity-motion/2"
SKIP = {"table", "desk", "floor", "floor_vis"}            # the simulator's own furniture: the Blender office provides it
MAIN_SRC = "/home/mukilan/dexterity_rl/src"                # typing / piano modules live on the main branch
# where each task sits in the office (Blender coordinates; desk top at Z = 0, floor at Z = -0.755): sim point `ref` lands on
# `at`, after turning the task by `yaw` degrees about Z
PLACEMENT = {"chopsticks": dict(ref=[0, 0, 0], at=[0, 0, 0], yaw=0),
             "typing": dict(ref=[0.095, -0.01, 0.012], at=[-0.6, -0.25, 0.0], yaw=180),     # on the desk, in front of the monitor
             "piano": dict(ref=[0.0, 0.0, 0.0], at=[-0.2, 1.75, -0.035], yaw=0)}            # across the room, facing the desk
COL = dict(queued=(0.15, 0.45, 1.0, 1.0), hit=(0.2, 1.0, 0.35, 1.0), wrong=(1.0, 0.15, 0.1, 1.0), pressed=(1.0, 0.62, 0.28, 1.0), off=(0, 0, 0, 0))


class _MainFirst:
    """import typing_* / piano_* from the main checkout: this branch carries older copies of them"""
    @staticmethod
    def find_spec(name, path=None, target=None):
        import importlib.util
        f = os.path.join(MAIN_SRC, name + ".py")
        if name.startswith(("typing_", "piano_")) and os.path.exists(f): return importlib.util.spec_from_file_location(name, f)
        return None


def need_main():
    if not any(isinstance(x, type) and x is _MainFirst for x in sys.meta_path): sys.meta_path.insert(0, _MainFirst)


# ------------------------------------------------------------------ geometry
def tess(gtype, size, n=32):
    gtype = G(int(gtype))                               # numpy ints don't compare equal to the pybind enum inside `in (...)`
    if gtype == G.mjGEOM_BOX:
        x, y, z = size; v = np.array([[sx * x, sy * y, sz * z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        return v, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    if gtype in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID):
        r = size[0]; hh = size[1] if gtype == G.mjGEOM_CAPSULE else 0.0
        sc = np.array(size) if gtype == G.mjGEOM_ELLIPSOID else np.array([r, r, r]); rings, verts = n // 2, []
        for i in range(rings + 1):
            th = np.pi * i / rings; off = hh if i <= rings // 2 else -hh
            for j in range(n):
                ph = 2 * np.pi * j / n; p = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * sc; p[2] += off; verts.append(p)
        f = [[i * n + j, i * n + j + n, i * n + (j + 1) % n] for i in range(rings) for j in range(n)] + \
            [[i * n + (j + 1) % n, i * n + j + n, i * n + (j + 1) % n + n] for i in range(rings) for j in range(n)]
        return np.array(verts), np.array(f)
    if gtype == G.mjGEOM_CYLINDER:
        r, hh = size[0], size[1]; ang = 2 * np.pi * np.arange(n) / n; ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
        v = np.vstack([np.c_[ring, np.full(n, -hh)], np.c_[ring, np.full(n, hh)], [[0, 0, -hh], [0, 0, hh]]])
        f = [t for j in range(n) for t in ([j, (j + 1) % n, n + (j + 1) % n], [j, n + (j + 1) % n, n + j], [2 * n, (j + 1) % n, j], [2 * n + 1, n + j, n + (j + 1) % n])]
        return v, np.array(f)
    raise ValueError(f"unsupported geom type {gtype}")


def mesh_of(m, g):
    if m.geom_type[g] == G.mjGEOM_MESH:
        i = m.geom_dataid[g]; va, nv, fa, nf = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        return m.mesh_vert[va:va + nv].astype(np.float32), m.mesh_face[fa:fa + nf].astype(np.int32)
    v, f = tess(m.geom_type[g], m.geom_size[g]); return v.astype(np.float32), f.astype(np.int32)


def classify(m, g, task):
    b = m.body(m.geom_bodyid[g]).name
    if b[:2] in ("l_", "r_"): return "housing" if any(k in b for k in ("mount", "wrist", "palm")) else "hand"
    if b.startswith("cs_"): return "stick"
    if task == "piano" and b.startswith("key_"):
        need_main(); import piano_scene as PS
        return "key_black" if PS.KEY_BLACK[int(b[4:])] else "key_white"
    if task == "typing" and b.startswith("key_"): return "keycap"
    return "base"


def parts_of(m, task):
    """name -> (geom, cls, static).  Visual geoms only (groups 0/1, visible); collision duplicates (group 2), the simulator's
    furniture and chopstick target objects (exported per episode) are left out."""
    per_body = {}
    for g in range(m.ngeom):
        if m.geom_group[g] > 1 or m.geom_rgba[g, 3] == 0 or m.geom_type[g] == G.mjGEOM_PLANE: continue
        b = m.body(m.geom_bodyid[g]).name
        if (m.geom(g).name or "") in SKIP or b.startswith("obj_"): continue
        per_body.setdefault(b, []).append(g)
    out = {}
    for b, gs in per_body.items():
        for k, g in enumerate(gs):
            name = b if len(gs) == 1 else (m.geom(g).name or f"{b}_{k}")
            if name.endswith("_geom"): name = name[:-5]
            out[name] = (g, classify(m, g, task), bool(m.body_weldid[m.geom_bodyid[g]] == 0))
    return out


def quat(mat):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(mat).reshape(3, 3).flatten()); return q


def forearm_frames(m, d):
    """per hand: origin at the mount, +Z pointing up the forearm (away from the fingers)"""
    out = {}
    for side in ("l", "r"):
        try: mount = m.body(f"{side}_mount").id; mid = m.body(f"{side}_middle_finger_distal").id
        except KeyError: continue
        o = d.xpos[mount].copy(); z = o - d.xpos[mid]; z /= np.linalg.norm(z)
        x = d.xmat[mount].reshape(3, 3)[:, 0]; x = x - z * (x @ z); x /= np.linalg.norm(x); y = np.cross(z, x)
        out[f"forearm_{side}"] = (o, np.stack([x, y, z], 1))
    return out


# ------------------------------------------------------------------ envs per task
def resolve(path):
    """checkpoints may live in this checkout or in the main one (typing / piano were registered on main)"""
    for c in (path, os.path.join(scene.ROOT, path), os.path.join(os.path.dirname(MAIN_SRC), path)):
        if os.path.exists(c): return os.path.abspath(c)
    raise FileNotFoundError(path)


def load(ckpt):
    """PPO teachers/experts (ActorCritic), SAC piano experts (tanh actor) and camera students (distill.Student, recurrent)"""
    ckpt = resolve(ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("algo") == "sac":
        need_main(); from piano_sac import load_actor; return ck, load_actor(ckpt, torch.device("cpu"))
    if "prop_dim" in ck:
        from distill import Student
        pol = Student(ck["prop_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval(); return ck, pol
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval(); return ck, pol


def make_env(task, ck=None, obj_set=""):
    if task == "chopsticks":
        import env as E
        kw = dict((ck or {}).get("env_kw") or {})
        if obj_set: kw["obj_set"] = obj_set
        if "prop_dim" in (ck or {}):                    # students see the 4 wrist/scene cameras
            from distill import IMG; return E.ChopstickEnv(seed=0, render=True, img=IMG, **kw), kw
        return E.ChopstickEnv(seed=0, **kw), kw
    need_main()
    if task == "typing":
        import typing_env as TE; return TE.TypingEnv(seed=123, reward_v=(ck or {}).get("reward_v", "t1")), {}
    import piano_env as PE
    return PE.PianoEnv(seed=0, reward_v=(ck or {}).get("reward_v", "p1"), weighted=(ck or {}).get("weighted", False), obs_v=(ck or {}).get("obs_v", "grid")), {}


# ------------------------------------------------------------------ rig
def export_rig(task, path, ckpt=None):
    """ckpt: build the scene that checkpoint was trained in (typing t5 -> full keyboard with Shift, digits and punctuation)"""
    ck = torch.load(resolve(ckpt), map_location="cpu", weights_only=False) if ckpt else None
    e, _ = make_env(task, ck); m, d = e.m, e.d; mujoco.mj_forward(m, d)
    arrays = {}; parts = parts_of(m, task)
    for name, (g, cls, static) in parts.items():
        v, f = mesh_of(m, g); arrays[name + "|v"] = v; arrays[name + "|f"] = f; arrays[name + "|cls"] = np.array(cls)
        if static: arrays[name + "|pose"] = np.r_[d.geom_xpos[g], quat(d.geom_xmat[g])].astype(np.float32)
    p = PLACEMENT[task]; legends = {}
    if task == "typing":                                  # keycap legends (the simulator draws them as textures): Blender adds text
        import typing_scene as TS
        for c in e.KO:
            n = f"key_{TS.kname(c)}"; sh = TS.UNSHIFT.get(c)
            legends[n] = "shift" if c in ("LS", "RS") else "" if c == " " else c.upper() if c.isalpha() else f"{sh}\n{c}" if sh else c
    arrays["meta"] = np.array(json.dumps(dict(task=task, legends=legends, ref=p["ref"], at=p["at"], yaw=p["yaw"], forearms=sorted(forearm_frames(m, d)),
                                              workspace=[float(scene.WS[0]), float(scene.WS[1]), float(scene.TABLE_Z)] if task == "chopsticks" else None)))
    np.savez_compressed(path, **arrays)
    print(f"rig {task}: {len(parts)} parts ({sum(s for _, _, s in parts.values())} fixed) -> {path}")


# ------------------------------------------------------------------ image sequences
def font(size):
    for f in ("DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        try: return ImageFont.truetype(f, size)
        except OSError: continue
    return ImageFont.load_default()


def screen_frame(prompt, typed, last_key, t, W=1280, H=768):
    """the monitor during typing: the prompt, what has actually been pressed (correct green, wrong red), a cursor and the key just pressed"""
    if len(prompt) > 200: return screen_frame_long(prompt, typed, last_key, t, W, H)
    im = Image.new("RGB", (W, H), (18, 20, 26)); dr = ImageDraw.Draw(im); f1, f2, f3 = font(34), font(30), font(120)
    dr.rectangle([0, 0, W, 56], fill=(34, 38, 48)); dr.text((24, 12), "typing test", font=f2, fill=(200, 205, 215))
    dr.text((W - 220, 12), f"t = {t:5.2f} s", font=f2, fill=(150, 155, 165))
    dr.text((40, 90), "prompt", font=f2, fill=(120, 125, 135)); y = 130
    for line in wrap(prompt, 52): dr.text((40, y), line, font=f1, fill=(170, 175, 185)); y += 44
    dr.text((40, y + 20), "typed", font=f2, fill=(120, 125, 135)); y0 = y + 60; x0 = 40; cw = dr.textlength("M", font=f1); per = 52
    pos = 0                                                     # replay the env's rule: a wrong key does not advance the prompt
    for i, c in enumerate(typed):
        ok = pos < len(prompt) and c == prompt[pos]; pos += ok
        cx, cy = x0 + (i % per) * cw, y0 + (i // per) * 46
        if c == " " and not ok: dr.rectangle([cx + 2, cy + 6, cx + cw - 2, cy + 38], outline=(235, 80, 70))
        dr.text((cx, cy), c, font=f1, fill=(90, 220, 120) if ok else (235, 80, 70))
    n = len(typed); cx, cy = x0 + (n % per) * cw, y0 + (n // per) * 46
    if int(t * 2) % 2 == 0: dr.rectangle([cx, cy + 4, cx + 3, cy + 40], fill=(230, 230, 235))
    if last_key is not None:
        lab = "space" if last_key == " " else last_key.upper()
        bw = max(160, dr.textlength(lab, font=f3) + 60); bx, by = W - bw - 40, H - 200
        dr.rounded_rectangle([bx, by, bx + bw, by + 160], 18, fill=(255, 158, 72)); dr.text((bx + 30, by + 10), lab, font=f3, fill=(30, 20, 10))
    return im


def screen_frame_long(prompt, typed, last_key, t, W=1280, H=768, per=52, show=9):
    """long passages: one scrolling text panel; typed text green, the next character underlined, the rest grey; a wrong key
    flashes red over the cursor and the stray keys so far are counted"""
    im = Image.new("RGB", (W, H), (18, 20, 26)); dr = ImageDraw.Draw(im); f1, f2, f3 = font(34), font(30), font(120)
    pos, wrong, last_wrong = 0, 0, False
    for c in typed:
        ok = pos < len(prompt) and c == prompt[pos]; pos += ok; wrong += not ok; last_wrong = not ok
    dr.rectangle([0, 0, W, 56], fill=(34, 38, 48)); dr.text((24, 12), "typing test", font=f2, fill=(200, 205, 215))
    wpm = (pos / 5) / (t / 60) if t > 1 else 0
    dr.text((W - 640, 12), f"{wpm:4.0f} wpm   stray keys {wrong:3d}   t = {t:5.1f} s", font=f2, fill=(150, 155, 165))
    lines, starts, i = wrap(prompt, per), [], 0
    for ln in lines: starts.append(prompt.index(ln, i)); i = starts[-1] + len(ln)
    cur = max(j for j, s0 in enumerate(starts) if s0 <= min(pos, len(prompt) - 1)); top = max(0, min(cur - 2, len(lines) - show))
    cw = dr.textlength("M", font=f1); y = 90
    for j in range(top, min(len(lines), top + show)):
        s0 = starts[j]
        for k, c in enumerate(lines[j]):
            g = s0 + k; x = 40 + k * cw
            dr.text((x, y), c, font=f1, fill=(90, 220, 120) if g < pos else (235, 235, 240) if g == pos else (110, 115, 125))
            if g == pos:
                dr.rectangle([x, y + 40, x + cw, y + 44], fill=(235, 80, 70) if (last_wrong and last_key) else (230, 230, 235))
        y += 62
    if last_key is not None:
        lab = "space" if last_key == " " else last_key
        bw = max(160, dr.textlength(lab, font=f3) + 60); bx, by = W - bw - 40, H - 190
        dr.rounded_rectangle([bx, by, bx + bw, by + 160], 18, fill=(235, 80, 70) if last_wrong else (255, 158, 72))
        dr.text((bx + 30, by + 10), lab, font=f3, fill=(30, 20, 10))
    return im


def wrap(s, n):
    out, line = [], ""
    for w in s.split(" "):
        if len(line) + len(w) + 1 > n and line: out.append(line); line = w
        else: line = (line + " " + w).strip()
    return out + ([line] if line else [])


def notes_frame(Gm, on, t, xs, black, look=75, W=1600, H=420):
    """falling notes: the song's queued keys (blue bars) fall onto a keyboard strip; pressed keys light green (in the song) or red (not)"""
    im = Image.new("RGB", (W, H), (14, 12, 16)); dr = ImageDraw.Draw(im)
    x0, x1 = xs.min() - 0.012, xs.max() + 0.012; X = lambda x: (x - x0) / (x1 - x0) * W; ky = H - 70; sy = (ky - 10) / look
    for k in range(Gm.shape[1]):
        w = (0.010 if black[k] else 0.0215) / (x1 - x0) * W; col = (90, 140, 255) if not black[k] else (60, 100, 220)
        seg = Gm[t:t + look, k]; i = 0
        while i < len(seg):
            if seg[i]:
                j = i
                while j < len(seg) and seg[j]: j += 1
                dr.rounded_rectangle([X(xs[k]) - w / 2, ky - j * sy, X(xs[k]) + w / 2, ky - i * sy], 4, fill=col); i = j
            else: i += 1
    for k in np.argsort(black):                                  # white keys first, black on top
        w = (0.010 if black[k] else 0.0225) / (x1 - x0) * W; h = 40 if black[k] else 66
        g = Gm[t, k] if t < len(Gm) else False
        col = ((60, 210, 100) if g else (230, 70, 60)) if on[k] else ((120, 160, 255) if g else ((25, 25, 28) if black[k] else (235, 232, 222)))
        dr.rectangle([X(xs[k]) - w / 2 + 1, ky, X(xs[k]) + w / 2 - 1, ky + h], fill=col)
    dr.line([0, ky, W, ky], fill=(255, 190, 120), width=2)
    return im


# ------------------------------------------------------------------ episodes
def run_episode(task, ckpt, name, obj="cube", seed=7, obj_set="", prompt=None, piece=None):
    ck, pol = load(ckpt); e, kw = make_env(task, ck, obj_set); m, d = e.m, e.d
    fps = int(round(1 / (0.04 if task != "typing" else 0.02)))          # one frame per policy step: chopsticks/piano 25 Hz, typing 50 Hz
    hid = [None]

    def act(o):
        if "prop_dim" in ck:                            # recurrent camera student: images + proprioception, keeps its hidden state
            im = torch.tensor(e.render_cams())[None, None]; pr = torch.tensor(e.proprio(), dtype=torch.float32)[None, None]
            a_, hid[0] = pol(im, pr, hid[0]); return a_[0, 0].clamp(-1, 1).detach().numpy()
        return pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).detach().numpy()
    seqdir = os.path.join(OUT, name + "_seq"); shutil.rmtree(seqdir, ignore_errors=True)
    if task == "chopsticks":
        import env as E
        e.spawn_r = 0.02; e.obj_types = [obj]; e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(obj) + seed); o = e.reset()
    elif task == "typing":
        o = e.reset(prompt=prompt or "the quick brown fox jumps over the lazy dog")
    else:
        need_main(); import piano_music as PM, piano_scene as PS
        P = PM.pieces(); P.update(PM.corpus_tests()); piece = piece or "twinkle-right"
        if piece not in P: raise SystemExit(f"unknown piece {piece}; choose from {sorted(P)}")
        o = e.reset(piece=P[piece])
    parts = parts_of(m, task); moving = {n: g for n, (g, c, s) in parts.items() if not s}
    tracks = {n: [] for n in moving}; colors, last_col = {}, {}; frames = 0; info = {}; lift = 0.0
    os.makedirs(seqdir, exist_ok=True)

    class Seq(list):    # monitor images go straight to disk (a 60 s typing clip is 3000 images, ~9 GB in memory); keeps the last and the size
        n, last = 0, None
        def append(self, im):
            self.n += 1; self.last = im; im.save(os.path.join(seqdir, f"{self.n:05d}.png"), optimize=True)
        def __len__(self): return self.n
        def __bool__(self): return self.n > 0
        def __getitem__(self, i): return self.last
    seq = Seq()
    key_parts = {int(n[4:]): n for n in moving if task == "piano" and n.startswith("key_")} if task == "piano" else {}
    tkeys = {n: n[4:] for n in moving if task == "typing" and n.startswith("key_")}

    def put(key, pos, mat):
        q = quat(mat); tr = tracks.setdefault(key, [])
        if tr and np.dot(q, tr[-1][3:]) < 0: q = -q
        tr.append([round(float(x), 6) for x in (*pos, *q)])

    def setcol(part, col, f):
        if last_col.get(part, COL["off"]) != col:
            colors.setdefault(part, []).append([f, *col]); last_col[part] = col

    def record():
        nonlocal frames
        for n, g in moving.items(): put(n, d.geom_xpos[g], d.geom_xmat[g])
        for n, (o_, R) in forearm_frames(m, d).items(): put(n, o_, R)
        if task == "chopsticks":
            og = e.objs[e.obj][3]; put("target_object", d.geom_xpos[og], d.geom_xmat[og])
        elif task == "typing":
            import typing_scene as TS
            for i, c in enumerate(e.KO):
                part = f"key_{TS.kname(c)}"
                if part in moving: setcol(part, COL["pressed"] if e.down[i] else COL["off"], frames)
            seq.append(screen_frame(e.prompt, list(e.typed), e.typed[-1] if e.typed and np.any(e.down) else None, frames / fps))
        else:
            t = min(e.t, e.T - 1); g = e.G[t]
            for k, part in key_parts.items():
                setcol(part, COL["hit"] if (e.on[k] and g[k]) else COL["wrong"] if e.on[k] else COL["queued"] if g[k] else COL["off"], frames)
            seq.append(notes_frame(e.G, e.on, t, PS.KEY_X, PS.KEY_BLACK))
        frames += 1

    record(); done = False
    while not done:
        with torch.no_grad(): o, r, done, info = e.step(act(o))
        info = info or {}; record()
        if task == "chopsticks": lift = max(lift, float(d.xpos[e.objs[e.obj][0]][2] - e.obj_rest))
    hold = fps
    for k in tracks: tracks[k] += [tracks[k][-1]] * hold
    for _ in range(hold if seq else 0): seq.append(seq.last)
    frames += hold
    mot = dict(format=FORMAT, task=task, fps=fps, frames=frames, units="metres, Z up, task coordinates (the add-on places the task's anchor)",
               tracks=tracks, colors=colors, sequences=[], episode=dict(ckpt=os.path.basename(os.path.dirname(resolve(ckpt))) + "/" + os.path.basename(ckpt), env=kw))
    if task == "chopsticks":
        og = e.objs[e.obj][3]; v, f = mesh_of(m, og)
        mot["target_object"] = dict(type=e.obj, size_m=[round(float(x), 5) for x in m.geom_size[og]], verts=np.round(v, 6).tolist(), faces=f.tolist())
        mot["episode"].update(object=obj, seed=seed, success=bool(info.get("success", 0)), lift_cm=round(100 * lift, 1))
    elif task == "typing":
        mot["episode"].update(prompt=e.prompt, typed="".join(e.typed), correct=int(e.pos), presses=int(e.n_press), wrong=int(e.n_wrong), seconds=round(e.t * 0.02, 2))
        mot["sequences"].append(dict(target="monitor_display", fallback="typing:screen", dir=os.path.basename(seqdir), frames=len(seq), size=list(seq[0].size)))
    else:
        mot["episode"].update(piece=piece, f1=round(float(info.get("f1", 0)), 3), precision=round(float(info.get("precision", 0)), 3), recall=round(float(info.get("recall", 0)), 3))
        mot["sequences"].append(dict(target="piano:notes_panel", fallback="piano:notes_panel", dir=os.path.basename(seqdir), frames=len(seq), size=list(seq[0].size)))
    if not seq: shutil.rmtree(seqdir, ignore_errors=True)
    os.makedirs(OUT, exist_ok=True); path = os.path.join(OUT, name + ".motion.json")
    json.dump(mot, open(path, "w"), separators=(",", ":"))
    ep = mot["episode"]; summary = {k: v for k, v in ep.items() if k not in ("ckpt", "env", "typed", "prompt")}
    print(f"motion {task}: {frames} frames, {len(tracks)} tracks, {sum(len(v) for v in colors.values())} colour keys, {len(seq)} images -> {path}  {summary}")
    return path


README_KIT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender", "README.md")).read() if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender", "README.md")) else ""


def kit():
    kd = os.path.join(OUT, "dexterity_blender_kit"); shutil.rmtree(kd, ignore_errors=True); os.makedirs(kd)
    for t in ("chopsticks", "typing", "piano"): export_rig(t, os.path.join(kd, f"rig_{t}.npz"))
    shutil.copy(os.path.join(scene.ROOT, "blender", "dexterity_addon.py"), kd); shutil.copy(os.path.join(scene.ROOT, "blender", "README.md"), kd)
    for p in (run_episode("chopsticks", os.path.join(scene.ROOT, "runs/abl_C_textbook_fixed/teacher_last.pt"), "sample_chopsticks_cube"),
              run_episode("typing", "checkpoints/typing/typing-t3-corpus.pt", "sample_typing", prompt="robots learn to type"),
              run_episode("piano", "checkpoints/pianist/piano-p4-corpus.pt", "sample_piano_twinkle", piece="twinkle-right")):
        shutil.copy(p, kd); sd = p.replace(".motion.json", "_seq")
        if os.path.isdir(sd): shutil.copytree(sd, os.path.join(kd, os.path.basename(sd)))
    z = shutil.make_archive(kd, "zip", OUT, "dexterity_blender_kit"); print("kit ->", z, f"({os.path.getsize(z) / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--kit", action="store_true"); ap.add_argument("--task", default="chopsticks", choices=["chopsticks", "typing", "piano"])
    ap.add_argument("--ckpt"); ap.add_argument("--obj", default="cube"); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--obj_set", default="")
    ap.add_argument("--prompt"); ap.add_argument("--piece"); ap.add_argument("--name"); ap.add_argument("--rig", action="store_true", help="write runs/blender/rig_<task>.npz")
    a = ap.parse_args()
    if a.kit: kit()
    elif a.rig: export_rig(a.task, os.path.join(OUT, a.name or f"rig_{a.task}.npz"), a.ckpt)
    else: run_episode(a.task, a.ckpt, a.name or f"{a.task}_{os.path.splitext(os.path.basename(a.ckpt))[0]}", a.obj, a.seed, a.obj_set, a.prompt, a.piece)
