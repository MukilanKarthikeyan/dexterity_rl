"""Matched rollouts for the comparison viewer: every model runs the SAME episode (object, size and start pose from one seed),
rendered from the SAME fixed camera, padded to the same length, so the viewer can play them in lock-step.

Each clip is 960x600 H.264 at 25 fps (real time): fixed wide view + close-up inset on the chopstick tips.
Policies act on the plain simulator (students see their usual training-style camera images); the presentation view is
rendered from a second, styled copy of the scene kept in sync by copying qpos every step.

Writes runs/compare/media/<model>_<obj>_s<seed>.mp4 + runs/compare/clips.json (outcome, per-step lift/force traces).
usage: python src/render_compare.py [--models t4,t5,t6,s4,s5] [--objs cube,...] [--seeds 0,1,2]
"""
import os, sys, json, argparse, subprocess, numpy as np, torch, mujoco, cv2
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, env as E, render_style as RS
from ppo import ActorCritic
from distill import Student, IMG

CK = next(p for p in (os.path.join(scene.ROOT, "checkpoints/chopsticks"), "/home/mukilan/dexterity_rl/checkpoints/chopsticks") if os.path.exists(os.path.join(p, "teacher-v6-best.pt")))
MODELS = {"t4": ("teacher-v4", "Teacher v4"), "t5": ("teacher-v5-final", "Teacher v5"), "t6": ("teacher-v6-best", "Teacher v6"),
          "s4": ("student-v4-cams", "Student v4"), "s5": ("student-v5-cams", "Student v5")}
FF = os.path.join(scene.ROOT, "third_party_dl/ffmpeg/ffmpeg")
W, H, IW, IH = 960, 600, 320, 240
EP_STEPS = E.EP_LEN + 25     # every clip padded to this many frames (episode cap + 1 s outcome hold)


def load(key, dev):
    ck = torch.load(os.path.join(CK, MODELS[key][0] + ".pt"), map_location=dev, weights_only=False)
    if "prop_dim" in ck: pol = Student(ck["prop_dim"], ck["act_dim"]).to(dev); student = True
    else: pol = ActorCritic(ck["obs_dim"], ck["act_dim"]).to(dev); student = False
    pol.load_state_dict(ck["model"]); pol.eval()
    return pol, student, dict(ck.get("env_kw") or {})


def episode(key, obj, seed, out_dir, dev):
    pol, student, kw = load(key, dev)
    e = E.ChopstickEnv(seed=seed, render=student, img=IMG, **kw); e.spawn_r = 0.02; e.obj_types = [obj]
    v = E.ChopstickEnv(seed=seed, pretty=True, **kw); RS.style_model(v.m); opt = RS.scene_option()
    assert v.m.nq == e.m.nq
    v.m.vis.global_.offwidth = max(v.m.vis.global_.offwidth, W); v.m.vis.global_.offheight = max(v.m.vis.global_.offheight, H)
    r = mujoco.Renderer(v.m, H, W); ri = mujoco.Renderer(v.m, IH, IW)
    wide = mujoco.MjvCamera(); wide.lookat[:] = scene.WS + [0.0, 0.0, 0.09]; wide.distance, wide.azimuth, wide.elevation = 0.62, 215, -14
    close = mujoco.MjvCamera(); close.distance, close.azimuth, close.elevation = 0.17, 235, -12
    e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(obj) + seed)
    o = e.reset(); h = None; done = False; info = {}; trace = []; look = None
    name = f"{key}_{obj}_s{seed}.mp4"
    ff = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
                           "-c:v", "libx264", "-crf", "25", "-preset", "medium", "-g", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           os.path.join(out_dir, name)], stdin=subprocess.PIPE)

    def frame():
        nonlocal look
        v.d.qpos[:] = e.d.qpos; v.d.qvel[:] = e.d.qvel; mujoco.mj_forward(v.m, v.d)
        tu, tl = e.tips(); tips = 0.5 * (tu + tl); look = tips if look is None else 0.8 * look + 0.2 * tips
        close.lookat[:] = look
        r.update_scene(v.d, wide, scene_option=opt); fr = r.render()[:, :, ::-1].copy()
        ri.update_scene(v.d, close, scene_option=opt); ins = ri.render()[:, :, ::-1]
        fr[H - IH - 12:H - 12, W - IW - 12:W - 12] = ins
        cv2.rectangle(fr, (W - IW - 13, H - IH - 13), (W - 12, H - 12), (235, 235, 235), 1)
        return fr

    fr = frame(); ff.stdin.write(fr.tobytes()); n = 1
    while not done:
        with torch.no_grad():
            if student:
                im = torch.tensor(e.render_cams(), device=dev)[None, None]; pr = torch.tensor(e.proprio(), dtype=torch.float32, device=dev)[None, None]
                act, h = pol(im, pr, h); act = act[0, 0]
            else:
                act = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0]
        o, rew, done, info = e.step(act.clamp(-1, 1).cpu().numpy())
        f = e.contact_forces(); op = e.d.xpos[e.objs[e.obj][0]]
        trace.append([round(100 * float(op[2] - e.obj_rest), 2), round(float(f[0]), 3), round(float(f[1]), 3), round(float(f[2]), 3)])
        fr = frame(); ff.stdin.write(fr.tobytes()); n += 1
    ok = bool(info.get("success", 0))
    why = "success" if ok else ("dropped chopsticks" if info.get("drop_cs") else "dropped object" if info.get("drop_obj") else "timeout")
    cv2.rectangle(fr, (W - 230, 12), (W - 12, 52), (40, 130, 40) if ok else (40, 40, 160), -1)
    cv2.putText(fr, why.upper(), (W - 220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    while n < EP_STEPS: ff.stdin.write(fr.tobytes()); n += 1          # freeze on the outcome so all clips share one length
    ff.stdin.close(); ff.wait(); r.close(); ri.close()
    return dict(model=key, obj=obj, seed=seed, file=name, success=ok, outcome=why, steps=len(trace), seconds=round(len(trace) * E.CTRL_DT, 2),
                size_mm=round(1000 * float(info.get("size", 0)), 1), max_lift_cm=round(max([t[0] for t in trace] + [0]), 1), trace=trace)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=",".join(MODELS)); ap.add_argument("--objs", default=",".join(scene.OBJ_TYPES))
    ap.add_argument("--seeds", default="0,1,2"); a = ap.parse_args()
    root = os.path.join(scene.ROOT, "runs/compare"); out = os.path.join(root, "media"); os.makedirs(out, exist_ok=True)
    mf = os.path.join(root, "clips.json"); clips = json.load(open(mf)) if os.path.exists(mf) else []
    have = {(c["model"], c["obj"], c["seed"]) for c in clips}; dev = torch.device("cuda")
    for seed in map(int, a.seeds.split(",")):
        for obj in a.objs.split(","):
            for key in a.models.split(","):
                if (key, obj, seed) in have: continue
                c = episode(key, obj, seed, out, dev); clips.append(c); have.add((key, obj, seed))
                json.dump(clips, open(mf, "w"))
                print(key, obj, seed, c["outcome"], f"lift {c['max_lift_cm']} cm", f"{c['seconds']} s", flush=True)
