"""Bowl-sorting evaluation on FIXED test episodes (no exploration noise) + optional clips for the comparison viewer.

Episode k at level L always uses rng seed 100000*L + k (same target class, distractors, sizes and start pose for every model),
always fresh starts (no mid-carry pool) and always the requested level (no easier-level mixing).
Help (strength of the scripted carry/release, see SortEnv._scaffold) is a test setting: 1 = v4 scaffold, 0 = policy alone.

usage: python src/sort_eval.py --ckpt runs/sort_v4/teacher_last.pt --name v4 --levels 0,1,2 --helps 1,0.5,0 --episodes 100 [--clips 4]
writes runs/sort_eval/<name>.json and, with --clips, runs/compare/media/sort_<name>_h<help>_L<level>_e<k>.mp4 + runs/compare/sort_clips.json
"""
import os, sys, json, argparse, subprocess, multiprocessing as mp, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, cv2, scene
from sort_env import SortEnv, EP_LEN
from ppo import ActorCritic
from sort_env import CLASSES

FF = os.path.join(scene.ROOT, "third_party_dl/ffmpeg/ffmpeg")
W, H = 960, 600
OUTCOMES = ("success", "drop_cs", "drop_obj", "wrong", "hand_touch", "flicked", "timeout")


class Policy:
    """teacher (privileged state) or camera student (4 cameras + proprio + target-class one-hot, GRU); same call for both"""
    def __init__(self, ck):
        self.student = "prop_dim" in ck
        if self.student:
            from distill import Student
            self.net = Student(ck["prop_dim"], ck["act_dim"])
        else: self.net = ActorCritic(ck["obs_dim"], ck["act_dim"])
        self.net.load_state_dict(ck["model"]); self.net.eval(); self.h = None
    def reset(self): self.h = None
    def __call__(self, e, o):
        with torch.no_grad():
            if not self.student: return self.net.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].numpy()
            pr = np.r_[e.proprio(), [float(e.target_bowl == "bowl_" + c) for c in CLASSES]]
            a, self.h = self.net(torch.tensor(e.render_cams())[None, None], torch.tensor(pr, dtype=torch.float32)[None, None], self.h)
            return a[0, 0].numpy()


def make(ckpt, level, help_, pretty=False):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pol = Policy(ck)
    kw = {k: v for k, v in (ck.get("env_kw") or {}).items() if k != "task"}
    e = SortEnv(seed=0, level=level, render=pol.student, img=96, **kw); e.assist = 0.3; e.help = help_; e.p_carry = 0.0; e.spawn_r = 0.06
    e._sample_level = lambda: level
    return pol, e, kw


def outcome(info):
    if info.get("success"): return "success"
    for k in OUTCOMES[1:-1]:
        if info.get(k): return k
    return "timeout"


def run(job):
    ckpt, level, help_, ks = job; torch.set_num_threads(1)
    pol, e, _ = make(ckpt, level, help_); res = []
    for k in ks:
        e.rng = np.random.default_rng(100000 * level + k); o = e.reset(); done = False; pol.reset()
        while not done:
            a = pol(e, o)
            o, r, done, info = e.step(np.clip(a, -1, 1))
        res.append(dict(k=k, level=level, help=help_, cls=e.target_bowl[5:], outcome=outcome(info), steps=e.t,
                        cleared=bool(info.get("cleared")), over=bool(info.get("over"))))
    return res


LABEL = {"success": "SORTED", "drop_cs": "DROPPED CHOPSTICKS", "drop_obj": "DROPPED OBJECT", "wrong": "WRONG BOWL",
         "hand_touch": "HAND TOUCHED OBJECT", "flicked": "NOT CARRIED", "timeout": "TIMEOUT"}


def clip(ckpt, name, level, help_, k, out_dir):
    import render_style as RS
    pol, e, kw = make(ckpt, level, help_)
    v = SortEnv(seed=0, level=level, pretty=True, **kw); RS.style_model(v.m); opt = RS.scene_option()
    v.m.vis.global_.offwidth = max(v.m.vis.global_.offwidth, W); v.m.vis.global_.offheight = max(v.m.vis.global_.offheight, H)
    r = mujoco.Renderer(v.m, H, W)
    e.rng = np.random.default_rng(100000 * level + k); o = e.reset(); pol.reset()
    gs = [g for (_, _, _, g) in e.objs.values()]
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 0.55, 215, -32
    bowls = np.array([np.r_[e.bowl_xy(b), scene.TABLE_Z] for b in e.bowls]); cam.lookat[:] = bowls.mean(0) + [0, 0, 0.06]
    fn = f"sort_{name}_h{help_:g}_L{level}_e{k}.mp4"
    ff = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
                           "-c:v", "libx264", "-crf", "25", "-preset", "medium", "-g", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           os.path.join(out_dir, fn)], stdin=subprocess.PIPE)
    tag = f"{name}  help {help_:g}  level {level}  target: {e.target_bowl[5:]} -> {dict(cube='red', sphere='blue', pill='green').get(e.target_bowl[5:], '')} bowl"

    def frame():
        v.d.qpos[:] = e.d.qpos; v.d.qvel[:] = e.d.qvel; v.d.mocap_pos[:] = e.d.mocap_pos
        for g in gs: v.m.geom_size[g] = e.m.geom_size[g]; v.m.geom_rbound[g] = e.m.geom_rbound[g]
        mujoco.mj_forward(v.m, v.d); r.update_scene(v.d, cam, scene_option=opt); fr = r.render()[:, :, ::-1].copy()
        cv2.putText(fr, tag, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(fr, f"t = {e.t * 0.04:4.1f} s", (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        return fr

    done = False; n = 0; ff.stdin.write(frame().tobytes())
    while not done:
        a = pol(e, o)
        o, rr, done, info = e.step(np.clip(a, -1, 1)); fr = frame(); ff.stdin.write(fr.tobytes()); n += 1
    oc = outcome(info); ok = oc == "success"
    cv2.rectangle(fr, (W - 300, 12), (W - 12, 52), (40, 130, 40) if ok else (40, 40, 160), -1)
    cv2.putText(fr, LABEL[oc], (W - 290, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    for _ in range(EP_LEN + 25 - n): ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait(); r.close()
    return dict(model=name, help=help_, level=level, k=k, file=fn, outcome=oc, cls=e.target_bowl[5:], seconds=round(n * 0.04, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--levels", default="0,1,2"); ap.add_argument("--helps", default="1"); ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--clips", type=int, default=0); ap.add_argument("--clip_help", default="")
    a = ap.parse_args()
    levels = [int(x) for x in a.levels.split(",")]; helps = [float(x) for x in a.helps.split(",")]
    jobs = [(a.ckpt, L, h, list(range(i, a.episodes, 4))) for L in levels for h in helps for i in range(4)]
    with mp.get_context("spawn").Pool(a.workers) as p: eps = [x for r in p.map(run, jobs) for x in r]
    summ = []
    for L in levels:
        for h in helps:
            sub = [x for x in eps if x["level"] == L and x["help"] == h]; n = len(sub)
            row = dict(level=L, help=h, n=n, **{o: sum(x["outcome"] == o for x in sub) / n for o in OUTCOMES},
                       cleared=sum(x["cleared"] for x in sub) / n, per_class={c: float(np.mean([x["outcome"] == "success" for x in sub if x["cls"] == c] or [np.nan])) for c in ("cube", "sphere", "pill")})
            summ.append(row)
            print(f"level {L} help {h:g}: success {row['success']:.2f}  cleared {row['cleared']:.2f}  drop_cs {row['drop_cs']:.2f}  drop_obj {row['drop_obj']:.2f}  wrong {row['wrong']:.2f}  timeout {row['timeout']:.2f}", flush=True)
    os.makedirs(os.path.join(scene.ROOT, "runs/sort_eval"), exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, name=a.name, summary=summ, episodes=eps), open(os.path.join(scene.ROOT, f"runs/sort_eval/{a.name}.json"), "w"))
    if a.clips:
        out = os.path.join(scene.ROOT, "runs/compare/media"); os.makedirs(out, exist_ok=True)
        mf = os.path.join(scene.ROOT, "runs/compare/sort_clips.json"); clips = json.load(open(mf)) if os.path.exists(mf) else []
        ch = [float(x) for x in a.clip_help.split(",")] if a.clip_help else helps[:1]
        jobs = [(a.ckpt, a.name, L, h, k, out) for h in ch for L in levels for k in range(a.clips)]
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as p: new = p.starmap(clip, jobs)
        keys = {(c["model"], c["help"], c["level"], c["k"]) for c in new}
        clips = [c for c in clips if (c["model"], c["help"], c["level"], c["k"]) not in keys] + new
        json.dump(clips, open(mf, "w"), indent=0); print("clips:", ", ".join(f"{c['file']}={c['outcome']}" for c in new))
