"""Collect training curves, evals, checkpoints and media into site/ for the results artifact."""
import os, csv, json, glob, shutil, numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
OUT = R("site"); os.makedirs(os.path.join(OUT, "media"), exist_ok=True)


def read_csv(p):
    if not os.path.exists(p): return []
    rows = list(csv.DictReader(open(p)))
    f = lambda v: float(v) if v not in ("", "nan", None) else None
    return [{k: f(v) if k != "obj" else v for k, v in r.items()} for r in rows]


def smooth(rows, keys, n=360, win=25):
    if not rows: return []
    out = []; idx = np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)
    for i in idx:
        lo = max(0, i - win); seg = rows[lo:i + 1]; o = {"steps": rows[i]["steps"], "min": rows[i]["time_min"]}
        for k in keys:
            vals = [s[k] for s in seg if s.get(k) is not None and np.isfinite(s[k])]
            o[k] = round(float(np.mean(vals)), 5) if vals else None
        out.append(o)
    return out


KEYS = ["success", "max_lift_cm", "pinch_frac", "drop_chopstick", "drop_object", "ret", "policy_loss", "value_loss", "entropy", "kl", "std",
        "lift_target", "spawn_r", "pinch_force_N", "succ_cylinder", "succ_cube", "succ_sphere", "succ_pill", "lr"]
runs = {}
for name, d in [("v1", "teacher_v1_pinch_hack"), ("v2", "teacher_v2_flat_sticks"), ("v3", "teacher_v3_lowlift"), ("v4", "teacher_v4"), ("v5", "teacher_v5")]:
    rows = read_csv(R("runs", d, "train_log.csv"))
    if not rows: continue
    for r in rows: r.setdefault("lift_target", 0.06)
    runs[name] = dict(dir=d, iters=len(rows), steps=rows[-1]["steps"], minutes=rows[-1]["time_min"], curve=smooth(rows, KEYS),
                      stages=[(r["steps"], r["lift_target"], r["spawn_r"]) for i, r in enumerate(rows) if i == 0 or (r["lift_target"], r["spawn_r"]) != (rows[i - 1]["lift_target"], rows[i - 1]["spawn_r"])])

distill = read_csv(R("runs", "student_v5", "distill_log.csv"))


def load_eval(d):
    p = R("runs", d, "eval.json")
    if not os.path.exists(p): return None
    e = json.load(open(p))
    e["lifts"] = [dict(obj=x["obj"], lift=round(100 * x["max_lift"], 2), s=int(x["success"]), drop=int(x["drop_obj"]), size=round(1000 * x["size"], 1),
                       f=round(x["f_pinch"], 3)) for x in e.pop("episodes_detail")]
    for t in e.get("traces", []):
        tr = t["trace"]; t["trace"] = {k: [round(float(x[k]), 3) for x in tr] for k in tr[0]} if tr else {}
    return e


evals = {k: load_eval(d) for k, d in [("v3", "render_v3_final"), ("v4", "eval_teacher_v4"), ("v5best", "eval_teacher_v5"), ("teacher", "eval_teacher_v5_last"), ("student_v4", "eval_student_v4"), ("student", "eval_student_v5")]}


def ckpts(d):
    out = []
    for p in sorted(glob.glob(R("runs", d, "*.pt"))):
        n = os.path.basename(p)
        if n.startswith(("teacher_0", "student_0")) and not n.endswith("00.pt"): continue
        out.append(dict(path=os.path.relpath(p, ROOT), kb=os.path.getsize(p) // 1024))
    return out


checkpoints = {d: ckpts(d) for d in ["teacher_v3_lowlift", "teacher_v4", "teacher_v5", "student_v4"]}
for d, L in checkpoints.items():   # keep the table short: named ones plus every ~1000th iteration
    checkpoints[d] = [c for c in L if not os.path.basename(c["path"])[8:13].isdigit() or int(os.path.basename(c["path"])[8:13]) % 2000 == 0]

G = np.load(R("data/prior/grip.npz"), allow_pickle=True); P = np.load(R("data/prior/grip_prior.npz"))
grip = dict(info=json.loads(str(G["info"])), log=json.loads(str(G["log"])))
prior = dict(frames=int(P["Q"].shape[0]), cumvar=[round(float(x), 4) for x in np.cumsum(P["var"]) / np.sum(P["var"])][:10])


def copy_video(src, dst):
    if not os.path.exists(src): return None
    shutil.copy(src, os.path.join(OUT, "media", dst))
    c = cv2.VideoCapture(src); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, max(0, n * 2 // 3)); ok, fr = c.read()
    if ok: cv2.imwrite(os.path.join(OUT, "media", dst.replace(".webm", ".jpg")), fr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return dst


videos = []
for label, src, dst in [("Teacher v5 (best) · cube · held at 2.7 cm", "runs/eval_teacher_v5/cube_0_fail.webm", "v5_cube_0_fail.webm"),
                        ("Teacher v5 (best) · cylinder · held at 3.7 cm", "runs/eval_teacher_v5/cylinder_1_fail.webm", "v5_cylinder_1_fail.webm"),
                        ("Teacher v4 · pill · success", "runs/eval_teacher_v4/pill_0_success.webm", "t_pill_s0.webm"),
                        ("Teacher v4 · pill · success", "runs/eval_teacher_v4/pill_1_success.webm", "t_pill_s1.webm"),
                        ("Teacher v4 · cube · held at 5 cm", "runs/eval_teacher_v4/cube_0_fail.webm", "t_cube_0.webm"),
                        ("Teacher v4 · cylinder · held at 4 cm", "runs/eval_teacher_v4/cylinder_1_fail.webm", "t_cyl_1.webm"),
                        ("Teacher v4 · sphere", "runs/eval_teacher_v4/sphere_0_fail.webm", "t_sph_0.webm")]:
    v = copy_video(R(src), dst)
    if v: videos.append(dict(label=label, src="media/" + v, group="teacher"))
for f in sorted(glob.glob(R("runs/eval_student_v5/*.webm")))[:8]:
    n = os.path.basename(f); v = copy_video(f, "s_" + n)
    obj, _, res = n[:-5].split("_"); videos.append(dict(label=f"Student v5 · {obj} · {res}", src="media/" + v, group="student"))
for f in sorted(glob.glob(R("runs/eval_teacher_v5_last/*success*.webm")))[:4]:
    n = os.path.basename(f); v = copy_video(f, "v5_" + n); obj = n.split("_")[0]
    videos.append(dict(label=f"Teacher v5 final · {obj} · success", src="media/" + v, group="v5"))
history = []
for label, src, dst in [("v2: sticks laid flat on the table", "runs/render_v2/cube_0_fail.webm", "h_v2_flat.webm"),
                        ("v3: carries the object at 2 cm and stops", "runs/render_v3_final/cube_1_fail.webm", "h_v3_low.webm")]:
    v = copy_video(R(src), dst)
    if v: history.append(dict(label=label, src="media/" + v))

for src, dst in [("data/viz/clip3_240.jpg", "video_prior.jpg"), ("data/viz/prior_poses.jpg", "prior_poses.jpg"), ("data/viz/grip_final.jpg", "grip_final.jpg"),
                 ("data/viz/cams_v3.png", "cams.png")]:
    im = cv2.imread(R(src)); cv2.imwrite(os.path.join(OUT, "media", dst.replace(".png", ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 85])

# ---------- progress across training: milestone evaluations, per-episode spread, losses, one video each ----------
def wilson(k, n, z=1.96):
    if not n: return [0, 0]
    ph = k / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def t_at(run, key, val):   # training minutes at an iteration / step count
    rows = read_csv(R("runs", run, "train_log.csv")); best = min(rows, key=lambda r: abs(r[key] - val)); return best["time_min"]


def pick_video(d, prefer=("success",), order=("cube", "cylinder", "sphere", "pill", "carrom", "football")):
    V = sorted(glob.glob(R("runs", d, "*.webm")))
    for want in prefer:
        for o in order:
            for v in V:
                b = os.path.basename(v)
                if b.startswith(o) and want in b: return v
    return V[0] if V else None


TOFF = {}; acc = 0.0
for k in ["v1", "v2", "v3", "v4", "v5"]: TOFF[k] = acc; acc += runs[k]["minutes"]
TEACH = [("v2 snapshot", "v2", "render_v2", "teacher_v2_flat_sticks", 362, "laid both sticks flat to scoop"),
         ("v3 at 25 min", "v3", "render_v3", "teacher_v3_lowlift", 601, "pinches, barely lifts"),
         ("v3 final", "v3", "render_v3_final", "teacher_v3_lowlift", None, "carries at 2 cm, stalls"),
         ("v4 · 3 cm stage", "v4", "hist/t_v4_04000", "teacher_v4", 4000, "3 cm target, mid-stage"),
         ("v4 · end of 3 cm", "v4", "hist/t_v4_08050", "teacher_v4", 8050, "about to advance to 4 cm"),
         ("v4 · 4 cm stage", "v4", "hist/t_v4_09200", "teacher_v4", 9200, "first 6 cm successes"),
         ("v4 final", "v4", "eval_teacher_v4", "teacher_v4", None, "5 cm stage"),
         ("v5 · end of 5 cm", "v5", "hist/t_v5_02400", "teacher_v5", 2400, "about to reach 6 cm"),
         ("v5 · 171 min", "v5", "eval_teacher_v5", "teacher_v5", 2893, "best training success; v6 starts here"),
         ("v5 final", "v5", "eval_teacher_v5_last", "teacher_v5", None, "more success, more drops")]


def chop_point(label, run, d, rdir, it, note, x, xkey="h"):
    e = load_eval(d)
    if e is None: return None
    n = e["episodes"]; k = round(e["success"] * n); v = pick_video(d)
    name = "p_" + d.replace("/", "_") + ".webm"; vv = copy_video(v, name) if v else None
    return dict(label=label, run=run, note=note, x=round(x, 3), n=n, success=e["success"], ci=wilson(k, n), drop_obj=e["drop_object"], drop_cs=e["drop_chopstick"],
                lifts=[min(25.0, l["lift"]) for l in e["lifts"]], obj=[l["obj"] for l in e["lifts"]], succ=[l["s"] for l in e["lifts"]],
                video=("media/" + vv) if vv else None, vlabel=os.path.basename(v)[:-5].replace("_", " ") if v else None)


tp = []
for label, run, d, rdir, it, note in TEACH:
    m = runs[run]["minutes"] if it is None else t_at(rdir, "iter", it)
    q = chop_point(label, run, d, rdir, it, note, (TOFF[run] + m) / 60)
    if q: tp.append(q)
teacher_loss = [dict(run=k, h=round((TOFF[k] + c["min"]) / 60, 3), value_loss=c["value_loss"], policy_loss=c["policy_loss"], entropy=c["entropy"], success=c["success"],
                     lift=c["max_lift_cm"]) for k in ["v1", "v2", "v3", "v4", "v5"] for c in runs[k]["curve"]]

sp = []
for label, d, rnd, run in [("v4 student · round 10", "hist/s_v4_010", 10, "v4"), ("v4 student · round 30", "hist/s_v4_030", 30, "v4"),
                           ("v4 student · best (round 53)", "eval_student_v4", 53, "v4"), ("v5 student · best", "eval_student_v5", None, "v5")]:
    if rnd is None:
        try:
            import torch; rnd = torch.load(R("runs/student_v5/student_best.pt"), map_location="cpu", weights_only=False)["round"]
        except Exception: continue
    q = chop_point(label, run, d, None, rnd, "", rnd)
    if q: sp.append(q)
student_loss = {k: [dict(round=r["round"], bc_loss=r["bc_loss"], success=r["student_success"]) for r in read_csv(R("runs", f"student_{k}", "distill_log.csv"))] for k in ["v4", "v5"]}

FOFF = {}; acc = 0.0; frows = {}
for k, d in [("v0", "flick_v0_noprec"), ("v1", "flick_v1"), ("v2", "flick_v2")]:
    frows[k] = read_csv(R("runs", d, "train_log.csv")); FOFF[k] = acc; acc += frows[k][-1]["time_min"]
fp = []
for label, run, d, it, note in [("v0 · 4 min", "v0", "hist/f_v0_last", None, "no precision curriculum"), ("v1 · 500 it", "v1", "hist/f_v1_00500", 500, ""),
                                ("v1 · 1000 it", "v1", "hist/f_v1_01000", 1000, ""), ("v1 · 47 min", "v1", "hist/f_v1_47min", 1889, "one shared tolerance"),
                                ("v2 · 1500 it", "v2", "hist/f_v2_01500", 1500, "per-game tolerances"), ("v2 · 59 min", "v2", "flick_games_v2_59min", 2490, ""),
                                ("v2 · latest", "v2", "hist/f_v2_now", 7156, "carrom tolerance ×0.17"), ("v2 final", "v2", "flick_v2_games", None, "")]:
    g = R("runs", d, "games.json")
    if not os.path.exists(g): continue
    G2 = json.load(open(g))["results"]; rows = frows[run]
    m = rows[-1]["time_min"] if it is None else min(rows, key=lambda r: abs(r["iter"] - it))["time_min"]
    q = dict(label=label, run=run, note=note, x=round(FOFF[run] + m, 2))
    for tk, res in G2.items():
        det = res["detail"]; n = len(det); k = int(sum(x["success"] for x in det))
        q[tk] = dict(n=n, success=k / n if n else 0, ci=wilson(k, n), ang=[round(min(30.0, x["ang_err_deg"]), 2) for x in det if x.get("ang_err_deg") is not None])
    v = pick_video(d, prefer=("success",), order=("carrom", "football")); vv = copy_video(v, "p_" + d.replace("/", "_") + "_" + os.path.basename(v)) if v else None
    v2 = None
    for vf in sorted(glob.glob(R("runs", d, "football*success*.webm"))) + sorted(glob.glob(R("runs", d, "football*.webm"))):
        v2 = copy_video(vf, "p_" + d.replace("/", "_") + "_" + os.path.basename(vf)); v2l = os.path.basename(vf)[:-5].replace("_", " "); break
    q["videos"] = [x for x in [dict(src="media/" + vv, label=os.path.basename(v)[:-5].replace("_", " ")) if vv and not os.path.basename(v).startswith("football") else None,
                               dict(src="media/" + v2, label=v2l) if v2 else None] if x]
    fp.append(q)
ideal = json.load(open(R("runs/hist/f_ideal/games.json")))["results"]
flick_loss = [dict(run=k, m=round(FOFF[k] + r["time_min"], 2), value_loss=r["value_loss"], policy_loss=r["policy_loss"], carrom_hit=r.get("carrom_hit"), football_hit=r.get("football_hit"),
                   carrom_ang=r.get("carrom_ang_err_deg"), football_ang=r.get("football_ang_err_deg")) for k in frows for r in frows[k][::max(1, len(frows[k]) // 150)]]
progress = dict(teacher=dict(points=tp, loss=teacher_loss, runs={k: dict(start=round(TOFF[k] / 60, 3), end=round((TOFF[k] + runs[k]["minutes"]) / 60, 3)) for k in TOFF}),
                student=dict(points=sp, loss=student_loss),
                flick=dict(points=fp, loss=flick_loss, ideal={k: v["success"] for k, v in ideal.items()}, runs={k: dict(start=FOFF[k], end=FOFF[k] + frows[k][-1]["time_min"]) for k in FOFF}))

# ---------- reward iterations (all tasks) and two-hand typing ----------
import sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reward_history as _RH
_RH.build(); rewards = json.load(open(R("data/reward_history.json")))


def typing_data(runs_=("typing_v1", "typing_v2")):
    allrows, rend_all, off = [], [], 0.0; segs = []
    for run in runs_:
        rr = read_csv(R("runs", run, "train_log.csv"))
        if not rr: continue
        for r in rr: r["time_min"] += off; r["run"] = run
        segs.append(dict(run=run, start=off, end=rr[-1]["time_min"])); off = rr[-1]["time_min"]; allrows.append((run, rr))
    if not allrows: return None
    out = None
    for run, rows in allrows:
        d1 = typing_one(run, rows)
        if out is None: out = d1
        else:
            out["curve"] += d1["curve"]; out["renders"] += d1["renders"]; out["minutes"] = d1["minutes"]; out["steps"] += d1["steps"]
            out["sheet"] = d1["sheet"] or out["sheet"]
    out["segments"] = segs
    keep = len(out["renders"]) - 1          # only the newest render keeps all its videos
    for k, r in enumerate(out["renders"]):
        for j, v in enumerate(r["vids"]):
            if k != keep and j != len(r["vids"]) - 1: v["src"] = None
    return out


def typing_one(run, rows):
    K = ["complete", "frac", "accuracy", "wpm", "cpm", "wrong", "tokens", "value_loss", "policy_loss", "ret", "std"]
    curve = smooth(rows, K, n=300, win=15)
    rend = []
    for p in sorted(glob.glob(R("runs", run, "renders", "*", "summary.json"))):
        e = json.load(open(p)); d = os.path.dirname(p); tag = os.path.basename(d)
        m_ = None
        if e.get("iter") is not None:
            best = min(rows, key=lambda r: abs(r["iter"] - e["iter"])); m_ = best["time_min"]
        vids = []
        for i, res in enumerate(e["results"]):
            src = os.path.join(d, f"p{i}_{res['prompt'].replace(' ', '_')}.webm")
            vids.append(dict(prompt=res["prompt"], typed=res.get("typed", ""), correct=res["correct"], wrong=res["wrong"], wpm=res.get("wpm"), src=src))
        rend.append(dict(tag=tag, iter=e.get("iter"), minutes=m_, tokens=e.get("tokens"), complete=e["complete"], accuracy=e["accuracy"],
                         correct_chars=e["correct_chars"], total_chars=e["total_chars"], vids=vids))
    rend.sort(key=lambda x: (x["iter"] is None, x["iter"] or 0))
    for rr in rend:
        rr["run"] = run; rr["tag"] = f"{run.split('_')[-1]} {rr['tag']}"
        for j, v in enumerate(rr["vids"]):
            nm = copy_video(v["src"], f"ty_{run}_{rr['tag'].split()[-1]}_p{j}.webm"); v["src"] = ("media/" + nm) if nm else None
    sheet = None
    if rend:
        sp = R("runs", run, "renders", rend[-1]["tag"].split()[-1], "sheet.jpg")
        if os.path.exists(sp): shutil.copy(sp, os.path.join(OUT, "media", "ty_sheet.jpg")); sheet = "media/ty_sheet.jpg"
    return dict(run=run, minutes=rows[-1]["time_min"], steps=rows[-1]["steps"], curve=curve, renders=rend, sheet=sheet)


typing_info = typing_data()

videos.sort(key=lambda v: (0 if "v5" in v["label"] and "success" in v["label"] else 1 if "v5" in v["label"] else 2 if v["label"].startswith("Teacher") else 3))
registry = json.load(open(R("checkpoints/MANIFEST.json")))["checkpoints"]
data = dict(runs=runs, registry=registry, progress=progress, rewards=rewards, typing=typing_info, distill=distill, evals=evals, checkpoints=checkpoints, grip=grip, prior=prior, videos=videos, history=history)
json.dump(data, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"), allow_nan=False, default=lambda o: None)
print("wrote", os.path.join(OUT, "data.json"), os.path.getsize(os.path.join(OUT, "data.json")) // 1024, "KB;", len(videos), "videos")
