"""Progress clips for the chopstick pick-up stage: checkpoints of a run x curriculum levels, same start per level.
Wide view (left) + close-up on the hand (right), 1280x540 H.264 -> <run>/clips/<ckpt>_L<level>.mp4 + clips.json.

usage: python src/render_pickup.py --run runs/pickup_v2 [--ckpts teacher_00000,teacher_00500,teacher_last] [--levels 0,1,2,3]
"""
import os, sys, json, argparse, subprocess, numpy as np, torch, mujoco, cv2
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, pickup_env as P
from ppo import ActorCritic

FF = os.path.join(scene.ROOT, "third_party_dl/ffmpeg/ffmpeg"); W, H = 640, 540


def clip(ck_path, level, seed, out):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    e = P.PickupEnv(seed=seed); e.level = level
    while True:     # reset draws an easier level 30% of the time: redraw until it is the asked one
        e.rng = np.random.default_rng(seed); o = e.reset(); seed += 1000
        if e.lvl == level: break
    e.m.vis.global_.offwidth = max(e.m.vis.global_.offwidth, W); e.m.vis.global_.offheight = max(e.m.vis.global_.offheight, H)
    r = mujoco.Renderer(e.m, H, W); wide = mujoco.MjvCamera(); close = mujoco.MjvCamera()
    wide.distance, wide.azimuth, wide.elevation = 0.55, 215, -22
    close.distance, close.azimuth, close.elevation = 0.25, 160, -25
    ff = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H}", "-r", "25", "-i", "-",
                           "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    done = False; info = {}; look = None
    while not done:
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        o, rew, done, info = e.step(a)
        R, oh = e.hand_frame(); mid = 0.5 * (e.d.xpos[e.cs["cs_upper"][0]] + e.d.xpos[e.cs["cs_lower"][0]])
        tgt = 0.5 * (oh + mid); look = tgt if look is None else 0.85 * look + 0.15 * tgt
        wide.lookat[:] = look; close.lookat[:] = oh + R @ np.array([0.0, 0.03, -0.1])
        r.update_scene(e.d, wide); f1 = r.render()[:, :, ::-1].copy(); r.update_scene(e.d, close); f2 = r.render()[:, :, ::-1].copy()
        fr = np.hstack([f1, f2]); err = e.errors()[0] * 1e3
        cv2.rectangle(fr, (0, 0), (2 * W, 34), (20, 20, 20), -1)
        cv2.putText(fr, f"level {level}  {os.path.basename(ck_path)[8:-3]}  ({ck.get('steps', 0) / 1e6:.1f}M steps)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(fr, f"t={e.t * 0.04:4.1f}s  grip error {err[0]:5.1f} / {err[1]:5.1f} mm", (560, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        ff.stdin.write(fr.tobytes())
    ok = bool(info.get("success", 0))
    for _ in range(12):
        cv2.rectangle(fr, (2 * W - 190, 0), (2 * W, 34), (40, 120, 40) if ok else (40, 40, 150), -1)
        cv2.putText(fr, "SEATED" if ok else "NOT SEATED", (2 * W - 180, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait(); r.close()
    return dict(ckpt=os.path.basename(ck_path), steps=int(ck.get("steps", 0)), level=level, success=ok, best_err_mm=round(1e3 * info.get("best_err", 1), 1), file=os.path.basename(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpts", default=""); ap.add_argument("--levels", default="0,1,2,3")
    ap.add_argument("--seed", type=int, default=11); a = ap.parse_args()
    run = os.path.join(scene.ROOT, a.run) if not os.path.isabs(a.run) else a.run
    cks = a.ckpts.split(",") if a.ckpts else None
    if cks is None:      # five evenly spaced checkpoints + last
        allc = sorted(f[:-3] for f in os.listdir(run) if f.startswith("teacher_0") and f.endswith(".pt"))
        cks = [allc[int(i)] for i in np.linspace(0, len(allc) - 1, 5)] + ["teacher_last"]
    out = os.path.join(run, "clips"); os.makedirs(out, exist_ok=True); res = []
    for c in dict.fromkeys(cks):
        for lv in map(int, a.levels.split(",")):
            res.append(clip(os.path.join(run, c + ".pt"), lv, a.seed + lv, os.path.join(out, f"{c}_L{lv}.mp4")))
            json.dump(res, open(os.path.join(out, "clips.json"), "w"), indent=1)
            print(res[-1], flush=True)
