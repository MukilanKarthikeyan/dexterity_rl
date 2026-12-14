"""High-resolution clips for the ablation viewer: every arm x training stage x object, same seed per object.
Each clip = wide view that follows the hand and object (left) + close-up locked on the chopstick tips (right), 1280x540 H.264.
Writes runs/viewer/media/<arm>_<stage>_<obj>.mp4 and runs/viewer/clips.json (outcome, lift, length per clip).

usage: python src/render_stages.py [--arms A,B,C,D] [--objs cube,...]
"""
import os, sys, json, argparse, subprocess, numpy as np, torch, mujoco, cv2
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, env as E, render_style as RS
from ppo import ActorCritic

ARMS = {"A": "abl_A_current_open", "B": "abl_B_textbook_open", "C": "abl_C_textbook_fixed", "D": "abl_D_current_fixed"}
STAGES = [("00000", "0M"), ("00200", "0.9M"), ("00550", "2.5M"), ("01100", "5.1M"), ("01650", "7.6M"), ("last", "10M")]
COL = {"A": (232, 145, 58), "B": (200, 90, 200), "C": (60, 180, 120), "D": (70, 140, 230)}     # BGR for cv2 (matches the page)
FF = os.path.join(scene.ROOT, "third_party_dl/ffmpeg/ffmpeg")
W, H = 640, 540


def clip(arm, it, label, obj, seed, out_dir):
    ck = torch.load(os.path.join(scene.ROOT, "runs", ARMS[arm], f"teacher_{it}.pt"), map_location="cpu", weights_only=False)
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    e = E.ChopstickEnv(seed=seed, pretty=True, **(ck.get("env_kw") or {})); e.spawn_r = 0.02; e.obj_types = [obj]
    RS.style_model(e.m); opt = RS.scene_option()
    e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(obj) + seed)
    e.m.vis.global_.offwidth = max(e.m.vis.global_.offwidth, W); e.m.vis.global_.offheight = max(e.m.vis.global_.offheight, H)
    r = mujoco.Renderer(e.m, H, W); wide = mujoco.MjvCamera(); close = mujoco.MjvCamera()
    wide.distance, wide.azimuth, wide.elevation = 0.6, 215, -18
    close.distance, close.azimuth, close.elevation = 0.2, 235, -12
    o = e.reset(); done = False; look = None; lift = 0.0
    path = os.path.join(out_dir, f"{arm}_{label}_{obj}.mp4")
    ff = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H}", "-r", "25", "-i", "-",
                           "-c:v", "libx264", "-crf", "26", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    info = {}
    while not done:
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        o, rew, done, info = e.step(a)
        tu, tl = e.tips(); tips = 0.5 * (tu + tl); op = e.d.xpos[e.objs[e.obj][0]].copy()
        tgt = 0.5 * (tips + op); look = tgt if look is None else 0.85 * look + 0.15 * tgt
        lift = max(lift, 100 * (op[2] - e.obj_rest))
        wide.lookat[:] = look; close.lookat[:] = tips
        r.update_scene(e.d, wide, scene_option=opt); f1 = r.render()[:, :, ::-1].copy()
        r.update_scene(e.d, close, scene_option=opt); f2 = r.render()[:, :, ::-1].copy()
        fr = np.hstack([f1, f2])
        cv2.rectangle(fr, (0, 0), (2 * W, 34), (20, 20, 20), -1)
        cv2.putText(fr, f"{arm}  {label}  {obj}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COL[arm], 2, cv2.LINE_AA)
        cv2.putText(fr, f"t={e.t * E.CTRL_DT:4.1f}s   lift {100 * (op[2] - e.obj_rest):5.1f} cm", (300, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(fr, "close-up on the tips", (W + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
        ff.stdin.write(fr.tobytes())
    ok = bool(info.get("success", 0))
    for _ in range(12):     # hold the last frame 0.5 s with the outcome
        cv2.rectangle(fr, (2 * W - 190, 0), (2 * W, 34), (40, 120, 40) if ok else (40, 40, 150), -1)
        cv2.putText(fr, "SUCCESS" if ok else "FAIL", (2 * W - 170, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait(); r.close()
    return dict(arm=arm, stage=label, steps_it=it, obj=obj, success=ok, lift_cm=round(lift, 1), seconds=round(e.t * E.CTRL_DT, 2),
                drop_cs=bool(info.get("drop_cs", 0)), drop_obj=bool(info.get("drop_obj", 0)), file=os.path.basename(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="A,B,C,D"); ap.add_argument("--objs", default=",".join(scene.OBJ_TYPES))
    ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
    out = os.path.join(scene.ROOT, "runs/viewer/media"); os.makedirs(out, exist_ok=True)
    mf = os.path.join(scene.ROOT, "runs/viewer/clips.json"); clips = json.load(open(mf)) if os.path.exists(mf) else []
    have = {(c["arm"], c["stage"], c["obj"]) for c in clips}
    for arm in a.arms.split(","):
        for it, label in STAGES:
            for obj in a.objs.split(","):
                if (arm, label, obj) in have: continue
                c = clip(arm, it, label, obj, a.seed, out); clips.append(c); have.add((arm, label, obj))
                json.dump(clips, open(mf, "w"), indent=1)
                print(arm, label, obj, "success" if c["success"] else "fail", f"lift {c['lift_cm']} cm", flush=True)
