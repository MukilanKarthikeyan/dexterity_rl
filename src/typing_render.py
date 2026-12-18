"""Render a typing checkpoint on fixed typing-test prompts: one video per prompt plus a contact sheet and a JSON summary.

  python src/typing_render.py --ckpt runs/typing_v1/typing_last.pt --out runs/typing_v1/renders/latest
  python src/typing_render.py --loop runs/typing_v1 --every 20      # re-render the newest checkpoint every 20 minutes
  python src/typing_render.py --ckpt checkpoints/typing/typing-t2.pt --out renders/mine --no_test --prompt "Any sentence, any length."
      # -> real-time video + 1/4-speed video (--slow 4, --slow 1 for none) of your text
"""
import os, sys, json, time, glob, argparse, numpy as np, cv2, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import typing_env as TE
from typing_scene import KEY_ORDER
KEY_IDX = {c: i for i, c in enumerate(KEY_ORDER)}

# fixed evaluation prompts: two words, a letter string, a mixed line (same every render so they can be compared)
PROMPTS = ["the", "and you", "fjdk", "time sky", "qzx pal", "hello world"]
# t5 (full keyboard): capitals, digits, punctuation and shifted symbols
PROMPTS_FULL = ["The", "Hello, World!", "It's 10:45 (May 3).", "Total: $1,234.56", "x^2 + y = 7; a@b", 'She said "yes" - 100%!']
fname = lambda p: "".join(c if c.isalnum() else "_" for c in p)[:40]
W, H = 480, 360


import typing_scene as _TS
REV_NAMES = {v: k for k, v in _TS.KEY_NAMES.items() if k != " "}
FING = {"thumb": "thumb", "index_finger": "index", "middle_finger": "middle", "ring_finger": "ring", "pinky": "pinky"}
SEG = {"proximal": "base", "proximal_abd": "base", "middle": "mid", "distal": "tip"}


def who(m, body):
    """hand body -> ('L'/'R', finger, segment), or None if the body is not a finger"""
    n = m.body(body).name
    if n[:2] not in ("l_", "r_"): return None
    for f, short in FING.items():
        if n[2:].startswith(f + "_"): return n[0].upper(), short, SEG.get(n[3 + len(f):], "")
    return n[0].upper(), "palm" if "wrist" in n or "mount" in n else n[2:], ""


def contacts(env):
    """finger-key contacts now: list of (side, finger, segment, key, normal force N, position)"""
    m, d = env.m, env.d; out = []; f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]; g = (c.geom1, c.geom2); nm = [m.geom(x).name for x in g]
        k = [j for j in (0, 1) if nm[j].startswith("kg_")]
        if len(k) != 1: continue
        w = who(m, m.geom_bodyid[g[1 - k[0]]])
        if w is None: continue
        mujoco.mj_contactForce(m, d, i, f6); key = nm[k[0]][3:]; key = REV_NAMES.get(key, key)
        n = c.frame[:3].copy(); n = n if n[2] < 0 else -n          # direction the finger pushes the key
        out.append((*w, " " if key == "space" else key, abs(f6[0]), c.pos.copy(), n))
    return out


def track_touch(env):
    """last finger segment seen on each key, per physics substep (taps can bounce off before the key travels past 2 mm)"""
    lt = env.__dict__.setdefault("_touch", {}); t = env.d.time
    for c in contacts(env): lt[c[3]] = (f"{c[0]} {c[1]} {c[2]}", t, c[4])


def finger_on(env, key):
    """the finger segment on a key when it registers, else the last one to touch it within 30 ms (marked 'after bounce')"""
    on = sorted([c for c in contacts(env) if c[3] == key], key=lambda c: -c[4])
    if on: return f"{on[0][0]} {on[0][1]} {on[0][2]}"
    f = env.__dict__.get("_touch", {}).get(key)
    return f"{f[0]} (after bounce)" if f and env.d.time - f[1] < 0.03 else "?"


def contact_cam(env):
    """over the keyboard from the typist's side, tilted 20° so force arrows show; letters upright"""
    if not hasattr(env, "_ccam"):
        import typing_scene as TS
        c = mujoco.MjvCamera(); c.lookat[:] = [TS.SPACE_X, -0.005, TS.KB_Z]; c.distance = 0.30; c.elevation = -70; c.azimuth = 90
        env._ccam = c
    return env._ccam


def hand_hand(env):
    """contacts between two hand parts (finger on finger, or left hand on right): list of (part a, part b, depth m, position)"""
    m, d = env.m, env.d; out = []
    for i in range(d.ncon):
        c = d.contact[i]; a, b = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        if a[:2] in ("l_", "r_") and b[:2] in ("l_", "r_"): out.append((a, b, -c.dist, c.pos.copy()))
    return out


def mark_hand_hand(scn, hh):
    for *_, pos in hh:
        if scn.ngeom + 1 > scn.maxgeom: break
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.003, 0, 0]), pos, np.eye(3).ravel(),
                            np.array([0.1, 0.45, 1, 1], np.float32)); scn.ngeom += 1


def mark_contacts(scn, cons, glow=()):
    """red dot at each finger-key contact, orange arrow for the force on the key (3 cm per 0.5 N); glow: (contact, fade 0..1) for
    contacts that just ended, drawn fading so taps of a few ms stay visible for a few frames"""
    for (sd, fg, sg, key, fn, pos, nd), fade in [(c, 1.0) for c in cons] + list(glow):
        if scn.ngeom + 2 > scn.maxgeom: break
        al = np.float32(0.25 + 0.75 * fade) if fade < 1 else np.float32(1)
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.003 + 0.003 * min(fn, 1.0), 0, 0]), pos,
                            np.eye(3).ravel(), np.array([1, 0.1, 0.08, al], np.float32)); scn.ngeom += 1
        L = min(0.06, 0.03 * fn / 0.5)
        if L > 1e-3:
            g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                                          np.array([1, 0.6, 0.1, al], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.0015, pos - nd * L, pos); scn.ngeom += 1


def glow(env, cons, hold):
    """remember each contact at its strongest; return the ones not touching now that ended less than `hold` s ago, with a fade"""
    G = env.__dict__.setdefault("_glow", {}); t = env.d.time
    for c in cons:                         # same touch if seen within the last 3 ms: keep its strongest moment
        k = (c[0], c[1], c[2], c[3]); old = G.get(k)
        G[k] = (t, old[1] if old and t - old[0] <= 0.003 and old[1][4] > c[4] else c)
    now = {(c[0], c[1], c[2], c[3]) for c in cons}; out = []
    for k, (t0, c) in list(G.items()):
        if t - t0 > hold: del G[k]
        elif k not in now: out.append((c, 1 - (t - t0) / hold))
    return out


def projector(scn, w, h):
    """world point -> pixel for the scene's (left) camera"""
    c = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])     # camera[0] alone is the left stereo eye, ~3 cm off to the side
    P = np.array(c.pos); f = np.array(c.forward); u = np.array(c.up); rt = np.cross(f, u)
    hh = c.frustum_top; hw = hh * w / h; n = c.frustum_near
    def pr(x):
        v = np.asarray(x) - P; z = v @ f
        return (int(round(w / 2 + (v @ rt) / z * n / hw * w / 2)), int(round(h / 2 - (v @ u) / z * n / hh * h / 2)))
    return pr


def draw_contacts(img, pr, cons, glow_, hh):
    """2D markers on top of the image (3D markers get hidden inside the see-through fingers): blue = hand on hand,
    red dot + orange arrow = finger on key (arrow 3 cm per 0.5 N, drawn where the finger pushes), fading = just lifted"""
    for *_, pos in hh: cv2.circle(img, pr(pos), 4, (60, 140, 255), -1, cv2.LINE_AA)
    for (sd, fg, sg, key, fn, pos, nd), fade in sorted([(c, 1.0) for c in cons] + list(glow_), key=lambda x: x[1]):
        a = pr(pos); L = min(0.06, 0.03 * fn / 0.5); b = pr(pos - nd * L)
        if L > 1e-3: cv2.arrowedLine(img, b, a, (255, 150, 30), 2 if fade >= 1 else 1, cv2.LINE_AA, tipLength=0.3)
        rad = int(round(4 + 5 * min(fn, 1.0)))
        if fade >= 1:
            cv2.circle(img, a, rad + 1, (0, 0, 0), -1, cv2.LINE_AA); cv2.circle(img, a, rad, (255, 30, 25), -1, cv2.LINE_AA)
            lab = f"{sd} {fg}"; (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(img, (a[0] + rad + 2, a[1] - th - 3), (a[0] + rad + 6 + tw, a[1] + 3), (255, 255, 255), -1)
            cv2.putText(img, lab, (a[0] + rad + 4, a[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 20, 15), 1, cv2.LINE_AA)
        else: cv2.circle(img, a, rad, (255, 30, 25), 1 + int(2 * fade), cv2.LINE_AA)       # just lifted: ring that thins out
    return img


def contact_panel(env, r, opt, cons, hold=0.03):
    hh = hand_hand(env); gl = glow(env, cons, hold)
    r.update_scene(env.d, camera=contact_cam(env), scene_option=opt)
    img = draw_contacts(np.ascontiguousarray(r.render()), projector(r.scene, W, H), cons, gl, hh)
    rows = [(c, "") for c in sorted(cons, key=lambda c: -c[4])] + [(c, " lifted") for c, f in sorted(gl, key=lambda x: -x[1])]
    rows = rows[:6]; n = max(1, len(rows))
    cv2.rectangle(img, (0, img.shape[0] - 10 - 16 * n), (250, img.shape[0]), (20, 18, 16), -1)
    y = img.shape[0] - 8 - 16 * (n - 1)
    if not rows: cv2.putText(img, "no finger-key contact", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    for (sd, fg, sg, key, fn, _, _), tag in rows:
        col = (150, 150, 150) if tag else ((255, 140, 90) if env.down[env.kidx[key]] else (225, 225, 225))   # orange: key registered down
        cv2.putText(img, f"{sd} {fg} {sg} -> {'space' if key == ' ' else key.upper()}  {fn:.2f} N{tag}", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA); y += 16
    cv2.rectangle(img, (0, 0), (img.shape[1], 38), (20, 18, 16), -1)
    cv2.putText(img, "red: finger on key (arrow = force, ring = just lifted); orange key = pressed", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 110, 90), 1, cv2.LINE_AA)
    dm = max([x[2] for x in hh], default=0) * 1000
    cv2.putText(img, f"blue: hand touching hand  {len(hh)} now, deepest {dm:.2f} mm", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 160, 255), 1, cv2.LINE_AA)
    return img


def overlay(img, prompt, pos, typed, info_line):
    img = np.ascontiguousarray(img); y = 26
    cv2.rectangle(img, (0, 0), (img.shape[1], 62), (20, 18, 16), -1)
    x = 10; fit = (img.shape[1] - 20) // 17; s0 = 0
    if len(prompt) > fit: s0 = max(0, min(pos - fit // 3, len(prompt) - fit))     # long prompts scroll: the cursor stays a third of the way in
    for i, c in enumerate(prompt[s0:s0 + fit], s0):
        col = (110, 200, 110) if i < pos else ((60, 120, 255) if i == pos else (225, 225, 225))
        ch = "_" if c == " " else c
        cv2.putText(img, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA); x += 17
    cv2.putText(img, "typed: " + typed.replace(" ", "_")[-28:], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(img, info_line, (img.shape[1] - 10 - 9 * len(info_line), 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return img


def iso_cam(env):
    """orthographic isometric view from across the desk, front-right (azimuth -45°, 35.3° down): fingertips meet the keys in view"""
    if not hasattr(env, "_icam"):
        import typing_scene as TS
        c = mujoco.MjvCamera(); c.lookat[:] = [TS.SPACE_X, -0.04, TS.KB_Z + 0.03]; c.distance = 0.30
        c.elevation = -35.264; c.azimuth = -45; c.orthographic = 1; env._icam = c
    return env._icam


def tint_keys(env, hold):
    """pressed keys show an orange cap in every view while registered down and for `hold` s after (travel is only 2-4 mm).
    Textured materials ignore rgba in MuJoCo, so this swaps each key geom between its normal and its orange material."""
    m = env.m; t = env.d.time
    if not hasattr(env, "_kmat"):
        nm = [TE.TS.kname(c) for c in env.KO]
        env._kmat = [(m.geom(f"kg_{n}").id, m.material(f"mat_{n}").id, m.material(f"mat_{n}_dn").id) for n in nm]
        env._kdown = np.full(len(nm), -1e9)
    env._kdown[env.down] = t
    for k in env.typed[getattr(env, "_ntyped", 0):]:                    # presses between frames (typed "A" lit the "a" key)
        i = env.kidx[env.base(k)[0]]; env._kdown[i] = max(env._kdown[i], t - 0.02)
    env._ntyped = len(env.typed)
    for i, (g, up, dn) in enumerate(env._kmat): m.geom_matid[g] = dn if (env.down[i] or t - env._kdown[i] < hold) else up


def frame(env, r, opt, prompt, cons, slow, hold=0.03):
    """2x2: top | front / isometric | contacts"""
    tint_keys(env, max(hold, 0.06 if slow > 1 else 0.15))
    top, front = env.render_frame(r)
    r.update_scene(env.d, camera=iso_cam(env)); iso = np.ascontiguousarray(r.render())
    cv2.putText(iso, "isometric (orthographic)", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    ims = [cv2.resize(i, (W, H)) for i in (top, front, iso, contact_panel(env, r, opt, cons, hold))]
    g = np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)
    T = env.t * TE.DT_CTRL; line = f"t {T:4.1f}s  wpm {12 * env.pos / max(T, 1e-6):4.1f}  wrong {env.n_wrong}"
    if slow > 1: line = f"1/{slow:g} speed  " + line
    return overlay(g, prompt, env.pos, "".join(env.typed), line)


def run_prompt(env, pol, dev, prompt, r, video_path=None, max_s=None, slow=1.0, fps=50):
    """slow > 1 plays the video slowed down at `fps`: frames are taken inside the control step, one every 500/(slow*fps) physics
    substeps of 2 ms (1/10 speed at 50 fps = every substep). Real-time videos are 50 fps (every control step)."""
    o = env.reset(prompt=prompt); frames = []; done = False; info = None; by = []
    out_fps = 500 / (slow * max(1, int(round(500 / (slow * fps))))) if slow > 1 else 50      # 1/4 speed: a frame per 4 ms, 62.5 fps
    vw, n_fr = [None], [0]

    def emit(f):        # frames go straight to the file (a 60 s clip is 3000 frames, ~6 GB held in memory); every 25th kept for the sheet
        if vw[0] is None: vw[0] = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"VP80"), out_fps, (f.shape[1], f.shape[0]))
        vw[0].write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        if n_fr[0] % 25 == 0: frames.append(f)
        n_fr[0] += 1
    opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
    max_steps = int((max_s or (1.5 * len(prompt) + 2)) / TE.DT_CTRL); env.on_sub = None; env.__dict__.pop('_glow', None); env._ntyped = 0; env.__dict__.pop('_kdown', None); env.__dict__.pop('_kmat', None)
    for t in range(max_steps):
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0].clamp(-1, 1).cpu().numpy()
        every = max(1, int(round(500 / (slow * fps)))) if (video_path and slow > 1) else 0
        hold = max(0.03, 3 * every * 0.002)                      # contacts stay drawn (fading) for a few frames
        def sub(k):                        # every 2 ms substep: finger attribution, contact afterglow, slow-motion frames
            track_touch(env)
            if not video_path: return
            if every and k % every == every - 1: emit(frame(env, r, opt, prompt, contacts(env), slow, hold))
            else: glow(env, contacts(env), hold if every else 0.12)
        env.on_sub = sub
        env.on_press = lambda k: by.append(dict(key=k, finger=finger_on(env, k)))
        o, rew, done, info = env.step(a); cons = contacts(env); env.on_sub = None; env.on_press = None
        if video_path and slow <= 1: emit(frame(env, r, opt, prompt, cons, 1, hold=0.12))      # real time: every 20 ms step
        if done: break
    if info is None:
        T = env.t * TE.DT_CTRL
        info = dict(complete=0.0, chars=len(prompt), correct=env.pos, frac=env.pos / len(prompt), presses=env.n_press, wrong=env.n_wrong,
                    accuracy=env.pos / env.n_press if env.n_press else 0.0, wpm=12 * env.pos / T, typed="".join(env.typed))
    info = dict(info, fingers=by)
    if vw[0] is not None: vw[0].release()
    return info, frames


def typing_test(env, pol, dev, r):
    """the held-out typing test (12 passages, ~2060 characters), passage by passage, no video. A passage ends early if the hands
    stall for 1.5 s; the test then goes on with the next passage."""
    import typing_env as TE_
    lines = [" ".join(l.split()) for l in open(os.path.join(os.path.dirname(TE_.__file__), "..", "data", "typing_corpus_test.txt")) if l.strip()]
    if env.full:        # full keyboard: the opening ~170 characters of each original story (capitals and punctuation kept)
        st = [" ".join(b.split()) for b in open(os.path.join(os.path.dirname(TE_.__file__), "..", "data", "typing_stories.txt")).read().split("\n\n")
              if b.strip() and not b.startswith("#")]
        lines = [b[:b.rfind(" ", 0, 175)] for b in st]
    per = []
    for ln in lines:
        info, _ = run_prompt(env, pol, dev, ln, r, None, max_s=1.2 * len(ln) + 5)
        per.append(dict(chars=len(ln), correct=int(info["correct"]), presses=int(info["presses"]), wrong=int(info["wrong"]),
                        seconds=float(env.t * TE.DT_CTRL), complete=float(info["complete"])))
    C = sum(x["correct"] for x in per); N = sum(x["chars"] for x in per); P = sum(x["presses"] for x in per); S = sum(x["seconds"] for x in per)
    return dict(chars=N, correct=C, presses=P, wrong=sum(x["wrong"] for x in per), seconds=S, frac=C / N, accuracy=C / max(P, 1),
                wpm=12 * C / max(S, 1e-6), passages_completed=int(sum(x["complete"] for x in per)), passages=len(per), per_passage=per)


def render(ckpt, out, slow=4.0, test=True, fps=50):
    os.makedirs(out, exist_ok=True); dev = torch.device("cpu")
    from flick_games import load_policy
    pol = load_policy(ckpt, dev); ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    env = TE.TypingEnv(seed=123, render=True, reward_v=ck.get("reward_v", "t1"))
    import render_style; render_style.style_hands(env.m)        # one hand drawn (no collision-mesh double), blue links
    r = mujoco.Renderer(env.m, H, W)
    res = []; sheet = []
    prompts = PROMPTS_FULL if env.full else PROMPTS
    for i, p in enumerate(prompts):
        info, frames = run_prompt(env, pol, dev, p, r, os.path.join(out, f"p{i}_{fname(p)}.webm"))
        res.append(dict(prompt=p, **{k: (float(v) if isinstance(v, (float, np.floating, int)) else v) for k, v in info.items()}))
        print(f"  {p!r} -> {info['typed']!r}  fingers: " + ", ".join(f"{x['key'].replace(' ', '_')}:{x['finger']}" for x in info["fingers"]), flush=True)
        if frames:
            idx = np.linspace(0, len(frames) - 1, 4).astype(int)
            sheet.append(np.concatenate([cv2.resize(frames[j], (frames[j].shape[1] // 3, frames[j].shape[0] // 3)) for j in idx], 1))
    if slow > 1:        # the last prompt again, slowed down so each finger motion is visible
        p = prompts[-1]; run_prompt(env, pol, dev, p, r, os.path.join(out, f"slow{slow:g}_{fname(p)}.webm"), slow=slow, fps=fps)
    if sheet:
        wmax = max(s.shape[1] for s in sheet)
        sheet = [np.pad(s, ((0, 0), (0, wmax - s.shape[1]), (0, 0))) for s in sheet]
        cv2.imwrite(os.path.join(out, "sheet.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = dict(ckpt=ckpt, iter=ck.get("iter"), steps=ck.get("steps"), tokens=ck.get("tokens"), results=res,
                complete=float(np.mean([x["complete"] for x in res])), accuracy=float(np.mean([x["accuracy"] for x in res])),
                correct_chars=int(sum(x["correct"] for x in res)), total_chars=int(sum(len(x["prompt"]) for x in res)))
    if test:
        summ["test2000"] = T = typing_test(env, pol, dev, r)
        print(f"typing test: {T['correct']}/{T['chars']} chars, {T['wpm']:.1f} wpm, accuracy {T['accuracy']:.3f}, "
              f"{T['passages_completed']}/{T['passages']} passages finished", flush=True)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"rendered iter {summ['iter']}: {summ['correct_chars']}/{summ['total_chars']} chars, complete {summ['complete']:.2f}, "
          f"accuracy {summ['accuracy']:.2f}", flush=True)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--loop"); ap.add_argument("--every", type=float, default=20)
    ap.add_argument("--slow", type=float, default=4.0, help="also write the last prompt at 1/slow speed (1 = off)")
    ap.add_argument("--fps", type=float, default=50, help="target frame rate of the slow clip; frames are whole 2 ms physics steps, the exact rate keeps the slow-down")
    ap.add_argument("--prompt", action="append", help="type these prompts instead of the fixed test set (repeatable, any length)")
    ap.add_argument("--no_test", action="store_true", help="skip the 2000-character typing test")
    a = ap.parse_args()
    if a.prompt:      # any text: capitals lowered, characters the keyboard does not have (digits, punctuation) dropped
        PROMPTS[:] = [" ".join("".join(c for c in t.lower() if c in "abcdefghijklmnopqrstuvwxyz ").split()) for t in a.prompt]
        PROMPTS_FULL[:] = [" ".join(t.split()) for t in a.prompt]        # the full keyboard (t5) types them as written
    if a.loop:      # periodic renders while training runs: newest typing_XXXXX.pt every N minutes, until the run stops writing
        done = set()
        while True:
            cks = sorted(glob.glob(os.path.join(a.loop, "typing_[0-9]*.pt")))
            if cks and cks[-1] not in done:
                ck = cks[-1]; done.add(ck); it = os.path.basename(ck)[7:12]
                try: render(ck, os.path.join(a.loop, "renders", f"it{it}"), a.slow, fps=a.fps)
                except Exception as e: print("render failed", ck, e, flush=True)
            last = os.path.join(a.loop, "typing_last.pt")
            if os.path.exists(last) and time.time() - os.path.getmtime(last) > 600: break
            time.sleep(a.every * 60)
    else: render(a.ckpt, a.out, a.slow, test=not a.no_test, fps=a.fps)
