"""Render a typing checkpoint on fixed typing-test prompts: one video per prompt plus a contact sheet and a JSON summary.

  python src/typing_render.py --ckpt runs/typing_v1/typing_last.pt --out runs/typing_v1/renders/latest
  python src/typing_render.py --loop runs/typing_v1 --every 20      # re-render the newest checkpoint every 20 minutes
"""
import os, sys, json, time, glob, argparse, numpy as np, cv2, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import typing_env as TE
from typing_scene import KEY_ORDER
KEY_IDX = {c: i for i, c in enumerate(KEY_ORDER)}

# fixed evaluation prompts: two words, a letter string, a mixed line (same every render so they can be compared)
PROMPTS = ["the", "and you", "fjdk", "time sky", "qzx pal", "hello world"]
W, H = 480, 360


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
        mujoco.mj_contactForce(m, d, i, f6); key = nm[k[0]][3:]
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


def mark_contacts(scn, cons):
    """red dot at each finger-key contact, orange arrow for the force on the key (3 cm per 0.5 N)"""
    for sd, fg, sg, key, fn, pos, nd in cons:
        if scn.ngeom + 2 > scn.maxgeom: break
        g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.003 + 0.003 * min(fn, 1.0), 0, 0]), pos, np.eye(3).ravel(),
                                                      np.array([1, 0.1, 0.08, 1], np.float32)); scn.ngeom += 1
        L = min(0.06, 0.03 * fn / 0.5)
        if L > 1e-3:
            g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                                          np.array([1, 0.6, 0.1, 1], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.0015, pos - nd * L, pos); scn.ngeom += 1


def contact_panel(env, r, opt, cons):
    hh = hand_hand(env)
    r.update_scene(env.d, camera=contact_cam(env), scene_option=opt); mark_contacts(r.scene, cons); mark_hand_hand(r.scene, hh)
    img = np.ascontiguousarray(r.render())
    cv2.rectangle(img, (0, img.shape[0] - 18 - 16 * max(1, len(cons))), (215, img.shape[0]), (20, 18, 16), -1)
    y = img.shape[0] - 8 - 16 * (max(1, len(cons)) - 1)
    if not cons: cv2.putText(img, "no finger-key contact", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    for sd, fg, sg, key, fn, _, _ in sorted(cons, key=lambda c: -c[4])[:8]:
        col = (255, 140, 90) if env.down[KEY_IDX[key]] else (225, 225, 225)      # orange: that key is registered as down
        cv2.putText(img, f"{sd} {fg:6s} {sg:4s} -> {'space' if key == ' ' else key.upper():5s} {fn:4.2f} N", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA); y += 16
    cv2.rectangle(img, (0, 62), (img.shape[1], 100), (20, 18, 16), -1)
    cv2.putText(img, "red: finger on key (orange arrow = force)", (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 110, 90), 1, cv2.LINE_AA)
    dm = max([x[2] for x in hh], default=0) * 1000
    cv2.putText(img, f"blue: hand touching hand  {len(hh)} now, deepest {dm:.2f} mm", (8, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 160, 255), 1, cv2.LINE_AA)
    return img


def overlay(img, prompt, pos, typed, info_line):
    img = np.ascontiguousarray(img); y = 26
    cv2.rectangle(img, (0, 0), (img.shape[1], 62), (20, 18, 16), -1)
    x = 10
    for i, c in enumerate(prompt):
        col = (110, 200, 110) if i < pos else ((60, 120, 255) if i == pos else (225, 225, 225))
        ch = "_" if c == " " else c
        cv2.putText(img, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA); x += 17
    cv2.putText(img, "typed: " + typed.replace(" ", "_")[-28:], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(img, info_line, (img.shape[1] - 10 - 9 * len(info_line), 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return img


def frame(env, r, opt, prompt, cons, slow):
    ims = env.render_frame(r) + [contact_panel(env, r, opt, cons)]
    T = env.t * TE.DT_CTRL; line = f"t {T:4.1f}s  wpm {12 * env.pos / max(T, 1e-6):4.1f}  wrong {env.n_wrong}"
    if slow > 1: line = f"1/{slow:g} speed  " + line
    return overlay(np.concatenate([cv2.resize(i, (W, H)) for i in ims], 1), prompt, env.pos, "".join(env.typed), line)


def run_prompt(env, pol, dev, prompt, r, video_path=None, max_s=None, slow=1.0):
    """slow > 1 plays the video slowed down: frames are taken inside the control step (every 20/slow physics substeps of 2 ms)"""
    o = env.reset(prompt=prompt); frames = []; done = False; info = None; by = []
    opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
    max_steps = int((max_s or (1.5 * len(prompt) + 2)) / TE.DT_CTRL); env.on_sub = None
    for t in range(max_steps):
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0].clamp(-1, 1).cpu().numpy()
        every = max(1, int(round(20 / slow))) if (video_path and slow > 1) else 0
        def sub(k):
            track_touch(env)
            if every and k % every == every - 1: frames.append(frame(env, r, opt, prompt, contacts(env), slow))
        env.on_sub = sub
        env.on_press = lambda k: by.append(dict(key=k, finger=finger_on(env, k)))
        o, rew, done, info = env.step(a); cons = contacts(env); env.on_sub = None; env.on_press = None
        if video_path and slow <= 1 and t % 2 == 0: frames.append(frame(env, r, opt, prompt, cons, 1))
        if done: break
    if info is None:
        T = env.t * TE.DT_CTRL
        info = dict(complete=0.0, chars=len(prompt), correct=env.pos, frac=env.pos / len(prompt), presses=env.n_press, wrong=env.n_wrong,
                    accuracy=env.pos / env.n_press if env.n_press else 0.0, wpm=12 * env.pos / T, typed="".join(env.typed))
    info = dict(info, fingers=by)
    if video_path and frames:
        vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"VP80"), 25, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    return info, frames


def typing_test(env, pol, dev, r):
    """the held-out typing test (12 passages, ~2060 characters), passage by passage, no video. A passage ends early if the hands
    stall for 1.5 s; the test then goes on with the next passage."""
    import typing_env as TE_
    lines = [" ".join(l.split()) for l in open(os.path.join(os.path.dirname(TE_.__file__), "..", "data", "typing_corpus_test.txt")) if l.strip()]
    per = []
    for ln in lines:
        info, _ = run_prompt(env, pol, dev, ln, r, None, max_s=1.2 * len(ln) + 5)
        per.append(dict(chars=len(ln), correct=int(info["correct"]), presses=int(info["presses"]), wrong=int(info["wrong"]),
                        seconds=float(env.t * TE.DT_CTRL), complete=float(info["complete"])))
    C = sum(x["correct"] for x in per); N = sum(x["chars"] for x in per); P = sum(x["presses"] for x in per); S = sum(x["seconds"] for x in per)
    return dict(chars=N, correct=C, presses=P, wrong=sum(x["wrong"] for x in per), seconds=S, frac=C / N, accuracy=C / max(P, 1),
                wpm=12 * C / max(S, 1e-6), passages_completed=int(sum(x["complete"] for x in per)), passages=len(per), per_passage=per)


def render(ckpt, out, slow=4.0, test=True):
    os.makedirs(out, exist_ok=True); dev = torch.device("cpu")
    from flick_games import load_policy
    pol = load_policy(ckpt, dev); ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    env = TE.TypingEnv(seed=123, render=True, reward_v=ck.get("reward_v", "t1")); r = mujoco.Renderer(env.m, H, W)
    res = []; sheet = []
    for i, p in enumerate(PROMPTS):
        info, frames = run_prompt(env, pol, dev, p, r, os.path.join(out, f"p{i}_{p.replace(' ', '_')}.webm"))
        res.append(dict(prompt=p, **{k: (float(v) if isinstance(v, (float, np.floating, int)) else v) for k, v in info.items()}))
        print(f"  {p!r} -> {info['typed']!r}  fingers: " + ", ".join(f"{x['key'].replace(' ', '_')}:{x['finger']}" for x in info["fingers"]), flush=True)
        if frames:
            idx = np.linspace(0, len(frames) - 1, 4).astype(int)
            sheet.append(np.concatenate([cv2.resize(frames[j], (frames[j].shape[1] // 3, frames[j].shape[0] // 3)) for j in idx], 1))
    if slow > 1:        # the last prompt again, slowed down so each finger motion is visible
        p = PROMPTS[-1]; run_prompt(env, pol, dev, p, r, os.path.join(out, f"slow{slow:g}_{p.replace(' ', '_')}.webm"), slow=slow)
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
    ap.add_argument("--prompt", action="append", help="type these prompts instead of the fixed test set (repeatable)")
    a = ap.parse_args()
    if a.prompt: PROMPTS[:] = a.prompt
    if a.loop:      # periodic renders while training runs: newest typing_XXXXX.pt every N minutes, until the run stops writing
        done = set()
        while True:
            cks = sorted(glob.glob(os.path.join(a.loop, "typing_[0-9]*.pt")))
            if cks and cks[-1] not in done:
                ck = cks[-1]; done.add(ck); it = os.path.basename(ck)[7:12]
                try: render(ck, os.path.join(a.loop, "renders", f"it{it}"), a.slow)
                except Exception as e: print("render failed", ck, e, flush=True)
            last = os.path.join(a.loop, "typing_last.pt")
            if os.path.exists(last) and time.time() - os.path.getmtime(last) > 600: break
            time.sleep(a.every * 60)
    else: render(a.ckpt, a.out, a.slow)
