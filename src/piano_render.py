"""Render a piano checkpoint on RoboPianist's pieces: a video per piece, a 1/4-speed clip, a contact sheet and F1 scores.

  python src/piano_render.py --ckpt runs/piano_v1/piano_last.pt --out runs/piano_v1/renders/latest
  python src/piano_render.py --loop runs/piano_v1 --every 20                 # newest checkpoint every 20 minutes
  python src/piano_render.py --ckpt ... --out ... --piece twinkle-right       # one piece (repeatable)

Frame: falling-notes roll on top (one column per key, notes fall onto a flat keyboard drawn under it whose keys show what is
actually pressed, in the colours below; colour of a falling note = hand), then 2x2 views:
player's seat and isometric (both follow the hands), close top view, whole keyboard. Keys are coloured as in RoboPianist:
green = should be down and is, red = down but should not be, blue = should be down but is not.
"""
import os, sys, json, time, glob, argparse, numpy as np, cv2, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import piano_env as PE, piano_scene as PS, piano_music as PM

W, H = 640, 400                     # each view
ROLL_H, ROLL_S = 150, 2.0           # roll strip height (px) and seconds shown
KB_H = 44                           # flat keyboard under the roll (px)
KEY_RGB = dict(ok=(50, 215, 80), wrong=(240, 50, 40), missed=(90, 150, 255))
EVAL = ["c-major-scale-right", "d-major-scale-right", "twinkle-right", "c-major-scale-both", "d-major-scale-both",
        "chord-progression", "twinkle-rousseau", "nocturne-rousseau"]
HAND_COL = {"r": (90, 170, 255), "l": (255, 170, 80)}     # RGB: right hand blue, left orange


def colour_keys(env):
    m = env.m; g = env.G[min(env.t, len(env.G) - 1)]; on = env.on
    if not hasattr(env, "_kg"): env._kg = np.array([m.geom(f"kg_{k}").id for k in range(PS.NUM_KEYS)]); env._k0 = m.geom_rgba[env._kg].copy()
    rgba = env._k0.copy()
    rgba[on & g] = [0.2, 0.85, 0.3, 1]; rgba[on & ~g] = [0.95, 0.2, 0.15, 1]; rgba[~on & g] = [0.35, 0.6, 1.0, 1]
    m.geom_rgba[env._kg] = rgba


def follow_cams(env):
    """cameras centred between the two wrists (or on the one hand playing)"""
    d = env.d; xs = [d.xpos[env.m.body(f"{s}_wrist_r3").id][0] for s in "lr"]; cx = float(np.mean(xs)); span = abs(xs[1] - xs[0])
    c1 = mujoco.MjvCamera(); c1.lookat[:] = [cx, 0.06, PS.WH]; c1.distance = 0.55 + 0.6 * span; c1.elevation = -38; c1.azimuth = 90
    c2 = mujoco.MjvCamera(); c2.lookat[:] = [cx, 0.06, PS.WH + 0.02]; c2.distance = 0.30 + 0.5 * span; c2.elevation = -35.264; c2.azimuth = -45; c2.orthographic = 1
    c3 = mujoco.MjvCamera(); c3.lookat[:] = [cx, 0.05, PS.WH]; c3.distance = 0.45 + 0.6 * span; c3.elevation = -89; c3.azimuth = 90
    c4 = mujoco.MjvCamera(); c4.lookat[:] = [0, 0.05, PS.WH]; c4.distance = 1.35; c4.elevation = -89; c4.azimuth = 90
    return [c1, c2, c3, c4]


def roll_strip(env, width):
    """falling notes: x = key position along the whole keyboard, y = time until the note (bottom = now)"""
    img = np.full((ROLL_H, width, 3), 24, np.uint8); x0, x1 = -PS.PIANO_LEN / 2, PS.PIANO_LEN / 2
    X = lambda x: int((x - x0) / (x1 - x0) * (width - 1))
    for k in range(PS.NUM_KEYS):                                      # faint key columns, black keys darker
        if not PS.KEY_BLACK[k]: cv2.line(img, (X(PS.KEY_X[k] + PS.WW / 2), 0), (X(PS.KEY_X[k] + PS.WW / 2), ROLL_H), (40, 40, 40), 1)
    now = env.t * env.dt
    for p, s, e, f in env.notes:
        s, e = s + PE.LEAD - now, e + PE.LEAD - now
        if e < 0 or s > ROLL_S: continue
        k = p - PS.LOWEST_MIDI; xc = X(PS.KEY_X[k]); hw = max(2, int((PS.BW if PS.KEY_BLACK[k] else PS.WW) / (x1 - x0) * width / 2))
        y_s, y_e = ROLL_H - 1 - int(max(s, 0) / ROLL_S * ROLL_H), ROLL_H - 1 - int(min(e, ROLL_S) / ROLL_S * ROLL_H)
        col = HAND_COL["r" if f < 5 else "l"]
        cv2.rectangle(img, (xc - hw, y_e), (xc + hw, y_s), col, -1)
        if s > 0.05 and y_s - y_e > 10: cv2.putText(img, str(f % 5 + 1), (xc - 4, y_s - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(img, (0, ROLL_H - 1), (width, ROLL_H - 1), (230, 230, 230), 1)
    return img


def keyboard_strip(env, width):
    """flat keyboard aligned with the roll's columns: the notes land on it, and each key shows its state (same colours as in 3D);
    a key partly down is shaded grey by how far it has travelled"""
    img = np.full((KB_H, width, 3), 16, np.uint8); x0, x1 = -PS.PIANO_LEN / 2, PS.PIANO_LEN / 2
    X = lambda x: int(round((x - x0) / (x1 - x0) * (width - 1)))
    g = env.G[min(env.t, len(env.G) - 1)]; on = env.on; q = np.clip(env.key_state(), 0, 1)
    def col(k, base):
        if on[k] and g[k]: return KEY_RGB["ok"]
        if on[k]: return KEY_RGB["wrong"]
        if g[k]: return KEY_RGB["missed"]
        return tuple(int(c * (1 - 0.45 * q[k])) for c in base)        # partly pressed: darker
    for k in range(PS.NUM_KEYS):
        if PS.KEY_BLACK[k]: continue
        xa, xb = X(PS.KEY_X[k] - PS.WW / 2), X(PS.KEY_X[k] + PS.WW / 2)
        cv2.rectangle(img, (xa, 0), (xb, KB_H - 1), col(k, (235, 235, 235)), -1)
        cv2.line(img, (xb, 0), (xb, KB_H - 1), (90, 90, 90), 1)
    for k in range(PS.NUM_KEYS):
        if not PS.KEY_BLACK[k]: continue
        xa, xb = X(PS.KEY_X[k] - PS.BW / 2), X(PS.KEY_X[k] + PS.BW / 2)
        cv2.rectangle(img, (xa, 0), (xb, int(KB_H * 0.6)), col(k, (40, 40, 40)), -1)
        cv2.rectangle(img, (xa, 0), (xb, int(KB_H * 0.6)), (10, 10, 10), 1)
    for k in range(PS.NUM_KEYS):                                      # C labels for orientation
        if (k + PS.LOWEST_MIDI) % 12 == 0:
            cv2.putText(img, f"C{(k + PS.LOWEST_MIDI) // 12 - 1}", (X(PS.KEY_X[k]) - 7, KB_H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (110, 110, 110), 1, cv2.LINE_AA)
    return img


def frame(env, r, title, slow=1):
    colour_keys(env); ims = []
    for c in follow_cams(env):
        r.update_scene(env.d, camera=c); ims.append(np.ascontiguousarray(r.render()))
    for im, lab in zip(ims, ["player's seat", "isometric", "top (close)", "whole keyboard"]):
        cv2.putText(im, lab, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    g = np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)
    head = np.full((52, g.shape[1], 3), 16, np.uint8)
    P = env.tp / max(env.tp + env.fp, 1); R = env.tp / max(env.tp + env.fn, 1); F = 2 * P * R / max(P + R, 1e-9)
    txt = f"{title}   t {env.t * env.dt:5.1f}s   F1 {F:.2f} (precision {P:.2f}, recall {R:.2f})" + (f"   1/{slow:g} speed" if slow > 1 else "")
    cv2.putText(head, txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    leg = "keys (3D and the strip under the notes): green = right note down, blue = should be down, red = wrong key   notes: blue right, orange left, number = finger"
    cv2.putText(head, leg, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    return np.concatenate([head, roll_strip(env, g.shape[1]), keyboard_strip(env, g.shape[1]), g], 0)


def play(env, pol, piece, r=None, video=None, title="", slow=1.0, fps=25):
    """roll out a piece; with `video`, also write <video>.wav: the sound of the keys the hands actually pressed.
    Frames are written to disk as they are made (a long piece at 50 Hz no longer fits in memory); returns 4 thumbnails."""
    import piano_audio as PA
    o = env.reset(piece=piece); done = False; info = None; log = PA.make_log(env)
    every = max(1, int(round(env.nsub / slow))) if slow > 1 else 0
    out_fps = 1 / env.dt if not every else 1 / (env.dt / env.nsub * every) / slow
    st = dict(vw=None, n=0, thumbs=[])
    def emit():
        f = frame(env, r, title, slow if every else 1)
        if st["vw"] is None: st["vw"] = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"VP80"), out_fps, (f.shape[1], f.shape[0]))
        st["vw"].write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        if st["n"] % 25 == 0: st["thumbs"].append(cv2.resize(f, (f.shape[1] // 3, f.shape[0] // 3)))
        st["n"] += 1
    def sub(k):
        log()
        if video and every and k % every == every - 1: emit()
    env.on_sub = sub
    while not done:
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        o, rew, done, info = env.step(a)
        if video and not every: emit()
    env.on_sub = None; events = log.finish(); info = dict(info, played=len(events))
    if video: PA.synth(events, env.t * env.dt, video.replace(".webm", ".wav"), slow=slow if every else 1.0)
    if st["vw"] is not None:
        st["vw"].release()
        PA.mux(video, video.replace(".webm", ".wav"))          # one file with picture and sound (the .wav stays alongside)
    th = st["thumbs"]
    return info, [th[j] for j in np.linspace(0, len(th) - 1, 4).astype(int)] if th else []


def render(ckpt, out, names=None, slow=4.0, video=True):
    os.makedirs(out, exist_ok=True)
    from flick_games import load_policy
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("algo") == "sac":
        from piano_sac import load_actor; pol = load_actor(ckpt, torch.device("cpu"))
    else: pol = load_policy(ckpt, torch.device("cpu"))
    env = PE.PianoEnv(seed=0, render=True, reward_v=ck.get("reward_v", "p1"), weighted=ck.get("weighted", False), obs_v=ck.get("obs_v", "grid"))
    import render_style; render_style.style_hands(env.m)        # one hand drawn (no collision-mesh double), blue links
    r = mujoco.Renderer(env.m, H, W); P = PM.pieces(); res = {}; sheet = []
    HO = PM.corpus_tests() if not names else {}; P.update(HO)        # held-out real-music excerpts (never trained on)
    for nm in (names or EVAL + list(HO)):
        if nm not in P: continue
        info, fr = play(env, pol, P[nm], r, os.path.join(out, f"{nm}.webm") if video else None, nm)
        res[nm] = {k: float(v) for k, v in info.items()}
        print(f"  {nm:22s} F1 {info['f1']:.3f}  precision {info['precision']:.3f}  recall {info['recall']:.3f}"
              + (f"  sounded F1 {info['sf1']:.3f}" if 'sf1' in info else "") + (f"  right finger {info['right_finger']:.2f}, {info['fingers_used']:.0f} fingers" if 'right_finger' in info else ""), flush=True)
        if fr:
            sheet.append(np.concatenate(fr, 1))
    if video and slow > 1:
        nm = (names or ["twinkle-right"])[0] if names else "twinkle-right"
        play(env, pol, P[nm], r, os.path.join(out, f"slow{slow:g}_{nm}.webm"), nm, slow=slow)
    if sheet: cv2.imwrite(os.path.join(out, "sheet.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = dict(ckpt=ckpt, iter=ck.get("iter"), steps=ck.get("steps"), level=ck.get("level"), pieces=res,
                mean_f1=float(np.mean([v["f1"] for k, v in res.items() if k not in HO])) if res else 0.0,
                heldout_f1=float(np.mean([res[k]["f1"] for k in HO if k in res])) if HO else None)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"rendered iter {summ['iter']}: mean F1 {summ['mean_f1']:.3f} on RoboPianist's pieces"
          + (f", {summ['heldout_f1']:.3f} on held-out real music" if HO else ""), flush=True)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--loop"); ap.add_argument("--every", type=float, default=20)
    ap.add_argument("--piece", action="append"); ap.add_argument("--slow", type=float, default=4.0); ap.add_argument("--no_video", action="store_true")
    a = ap.parse_args()
    if a.loop:
        done = set()
        while True:
            # sort by iteration number: a text sort put piano_97000 after piano_100500 and the SAC loops stopped at 97000
            cks = sorted(glob.glob(os.path.join(a.loop, "piano_[0-9]*.pt")), key=lambda f: int(os.path.basename(f)[6:-3]))
            if cks and cks[-1] not in done:
                ck = cks[-1]; done.add(ck); it = os.path.basename(ck)[6:-3]
                try: render(ck, os.path.join(a.loop, "renders", f"it{it}"), a.piece, a.slow, not a.no_video)
                except Exception as e: print("render failed", ck, e, flush=True)
            last = os.path.join(a.loop, "piano_last.pt")
            if os.path.exists(last) and time.time() - os.path.getmtime(last) > 600: break
            time.sleep(a.every * 60)
    else: render(a.ckpt, a.out, a.piece, a.slow, not a.no_video)
