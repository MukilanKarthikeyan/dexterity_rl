"""Build site_picker/: every demo clip and chart, for choosing what goes to GitHub (git / no git, saved in the artifact's db).
Existing site clips are copied; newer renders (piano experts, p6, typing v3) are transcoded to small MP4 with sound where a
.wav exists. Writes site_picker/clips.json; index.html is written by hand.  python src/build_picker.py"""
import os, re, json, shutil, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "site_picker"); MED = os.path.join(OUT, "media")
FF = os.path.join(ROOT, "third_party_dl/ffmpeg/ffmpeg")
os.makedirs(MED, exist_ok=True)
clips = []

def add(cid, task, title, src, kind="video", poster=None, note=""):
    clips.append(dict(id=cid, task=task, title=title, src=src, kind=kind, poster=poster, note=note))

def transcode(src, name, wav=None, width=720):
    out = os.path.join(MED, name + ".mp4")
    if not os.path.exists(out):
        cmd = [FF, "-y", "-loglevel", "error", "-i", src] + (["-i", wav] if wav and os.path.exists(wav) else []) + \
              ["-vf", f"scale={width}:-2,fps=25", "-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-pix_fmt", "yuv420p"] + \
              (["-c:a", "aac", "-b:a", "80k", "-shortest"] if wav and os.path.exists(wav) else ["-an"]) + ["-movflags", "+faststart", out]
        subprocess.run(cmd, check=True)
    pj = os.path.join(MED, name + ".jpg")
    if not os.path.exists(pj): subprocess.run([FF, "-y", "-loglevel", "error", "-ss", "3", "-i", out, "-frames:v", "1", "-vf", "scale=480:-2", pj], check=True)
    return "media/" + name + ".mp4", "media/" + name + ".jpg"

# 1. clips already on the results site, with their labels from site/data.json
D = json.load(open(os.path.join(ROOT, "site/data.json"))); lab = {}
def walk(x):
    if isinstance(x, dict):
        if str(x.get("src", "")).endswith(".webm"): lab[x["src"]] = x.get("label")
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(D)
idx = open(os.path.join(ROOT, "site/index.html")).read()
for m in re.finditer(r'src="(media/[^"]+\.webm)"></video><figcaption>([^<]*)<', idx): lab.setdefault(m.group(1), m.group(2))
def task_of(f):
    if f.startswith(("pn_",)): return "Piano"
    if f.startswith("ty_"): return "Typing"
    if "flick" in f or f.startswith("p_hist_f"): return "Flicking"
    return "Chopsticks"
def guess(f):
    s = f[:-5]
    m = re.match(r"ty_typing_(v\d)_it(\d+)_p(\d)", s)
    if m: return f"Typing {m.group(1)} @ iteration {int(m.group(2))}, prompt {m.group(3)}"
    m = re.match(r"p_eval_(student|teacher)_(v\d)(_last)?", s)
    if m: return f"Chopsticks {m.group(1)} {m.group(2)}{' final' if m.group(3) else ''}: evaluation rollout"
    m = re.match(r"p_hist_([st])_(v\d)_(\d+)", s)
    if m: return f"Chopsticks {'student' if m.group(1) == 's' else 'teacher'} {m.group(2)} @ {int(m.group(3))}: training progress"
    m = re.match(r"p_render_(v\d)(_final)?", s)
    if m: return f"Chopsticks {m.group(1)}{' final' if m.group(2) else ''} render"
    return s.replace("_", " ")
for f in sorted(os.listdir(os.path.join(ROOT, "site/media"))):
    if not f.endswith(".webm"): continue
    src = os.path.join(ROOT, "site/media", f); shutil.copy2(src, os.path.join(MED, f))
    jp = src[:-5] + ".jpg"; po = None
    if os.path.exists(jp): shutil.copy2(jp, os.path.join(MED, f[:-5] + ".jpg")); po = "media/" + f[:-5] + ".jpg"
    l = lab.get("media/" + f); t = task_of(f)
    title = (f"{t}: {l}" if l and not l.startswith(t) else l) if l else guess(f)
    add(f[:-5], t, title, "media/" + f, poster=po, note="results site clip")

# 2. newer piano renders (p6 final; per-piece experts), with sound
def piano(run, sub, piece, cid, title, note):
    d = os.path.join(ROOT, "runs", run, "renders", sub); v = os.path.join(d, piece + ".webm")
    if not os.path.exists(v): print("missing", v); return
    s, p = transcode(v, cid, os.path.join(d, piece + ".wav")); add(cid, "Piano", title, s, poster=p, note=note)
for piece, name in [("twinkle-right", "Twinkle, right hand"), ("nocturne-rousseau", "Nocturne (excerpt)"), ("c-major-scale-both", "C major scale, both hands"),
                    ("chord-progression", "Chord progression"), ("heldout-folk", "Held-out folk tune"), ("heldout-piano", "Held-out piano piece"),
                    ("twinkle-rousseau", "Twinkle, both hands")]:
    piano("piano_v6r", "final", piece, f"p6_{piece}", f"Piano p6 generalist: {name}", "p6 final, wrist-frame note view")
piano("expert_ppo_twinkle", "it04100", "twinkle-right", "ex_ppo_twinkle", "Piano expert (PPO): Twinkle, F1 0.99", "per-piece expert")
piano("expert_sac_twinkle", "final", "twinkle-right", "ex_sac_twinkle", "Piano expert (SAC): Twinkle, F1 0.99", "per-piece expert")
piano("expert_ppo_nocturne", "it04000", "nocturne-rousseau", "ex_ppo_nocturne", "Piano expert (PPO): Nocturne, F1 0.785", "per-piece expert, best checkpoint")
piano("expert_sac_nocturne", "final", "nocturne-rousseau", "ex_sac_nocturne", "Piano expert (SAC): Nocturne, F1 0.68", "per-piece expert")
piano("expert_ppo_nocturne_ws", "final", "nocturne-rousseau", "ex_ws_nocturne", "Piano expert warm-started from p6: Nocturne, F1 0.48", "warm-start test")
q = os.path.join(ROOT, "reports/piano/media/nocturne_4way.mp4")
if os.path.exists(q):
    shutil.copy2(q, os.path.join(MED, "nocturne_4way.mp4"))
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", "8", "-i", q, "-frames:v", "1", "-vf", "scale=480:-2", os.path.join(MED, "nocturne_4way.jpg")], check=True)
    add("nocturne_4way", "Piano", "Piano: Nocturne, four policies in sync (PPO expert, SAC expert, warm start, p6)", "media/nocturne_4way.mp4", poster="media/nocturne_4way.jpg", note="comparison")

# 3. typing v3 (latest typing policy)
d = os.path.join(ROOT, "runs/typing_v3/renders/final")
for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
    if f.endswith(".webm"):
        cid = "ty3_" + f[:-5]; s, p = transcode(os.path.join(d, f), cid)
        add(cid, "Typing", "Typing v3: " + f[:-5].replace("_", " ").replace("slow4", "quarter speed,"), s, poster=p, note="typing v3 final")

# 4. charts
for f, t in [("reports/piano/pareto_precision_recall.png", "Piano: precision vs recall of every model, Pareto frontier"),
             ("reports/piano/progress.png", "Piano: training progress p1-p6")]:
    if os.path.exists(os.path.join(ROOT, f)):
        n = os.path.basename(f); shutil.copy2(os.path.join(ROOT, f), os.path.join(MED, n)); add("chart_" + n[:-4], "Charts", t, "media/" + n, kind="image")

json.dump(clips, open(os.path.join(OUT, "clips.json"), "w"), indent=0)
print(len(clips), "items;", sum(os.path.getsize(os.path.join(MED, f)) for f in os.listdir(MED)) // 2**20, "MiB")
