"""Blender exports and GitHub media for the clips the user marked "git" in the clip picker (site_picker/git_picks.json).

For every picked video: re-run the same episode (same checkpoint, object/seed, prompt or piece) through src/export_blender.py,
writing <id>.motion.json (+ image sequences) for blender/dexterity_addon.py. Then pack github_archive/:
  videos/   picked videos as mp4 (piano/typing re-rendered with render_style.style_hands by runs/after_sort_1217.sh; chopsticks as on the site)
  charts/   the picked charts
  blender/  dexterity_blender_<task>.zip: rig, add-on, README and the motions of that task
  index.md  what each file is, which checkpoint made it, and its licence (FürElise-trained = non-commercial)

usage: python src/export_picks.py [--jobs 6] [--only export|pack]
"""
import os, sys, json, shutil, argparse, subprocess
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("MUJOCO_GL", "egl")
FF = os.path.join(ROOT, "third_party_dl/ffmpeg/ffmpeg"); ARC = os.path.join(ROOT, "github_archive"); BL = os.path.join(ROOT, "runs/blender")
CK = "checkpoints/chopsticks/"
# evaluate.py seeds episode k of object t with 1000*index(t) + k + 7; export_blender uses 1000*index(t) + seed -> seed = 7 + k
CHOP = {  # id: (checkpoint, object, episode k) - matched by md5 against runs/<eval dir>/*.webm
    "h_v3_low": (CK + "teacher-v3-lowlift.pt", "cube", 1),
    "p_eval_student_v4": (CK + "student-v4-cams.pt", "pill", 1),
    "p_eval_student_v5": (CK + "student-v5-cams.pt", "pill", 0),
    "p_eval_teacher_v5_last": (CK + "teacher-v5-final.pt", "cube", 1),
    "p_hist_s_v4_010": ("runs/student_v4/student_010.pt", "cube", 0),
    "p_hist_s_v4_030": ("runs/student_v4/student_030.pt", "cube", 0),
    "p_hist_t_v4_04000": ("runs/teacher_v4/teacher_04000.pt", "cube", 0),
    "p_hist_t_v4_09200": ("runs/teacher_v4/teacher_09200.pt", "pill", 0),
    "s_sphere_0_fail": (CK + "student-v5-cams.pt", "sphere", 0),
    "v5_cube_0_fail": (CK + "teacher-v5-171min.pt", "cube", 0),
    "v5_cylinder_1_fail": (CK + "teacher-v5-171min.pt", "cylinder", 1),
    "v5_pill_1_success": (CK + "teacher-v5-final.pt", "pill", 1),
}
PIANO = {  # id: (checkpoint, piece)
    "ex_ppo_nocturne": ("runs/expert_ppo_nocturne/piano_04000.pt", "nocturne-rousseau"),
    "ex_ppo_twinkle": ("runs/expert_ppo_twinkle/piano_04100.pt", "twinkle-right"),
    "ex_sac_twinkle": ("runs/expert_sac_twinkle/piano_last.pt", "twinkle-right"),
    "p6_c-major-scale-both": ("runs/piano_v6r/piano_last.pt", "c-major-scale-both"),
    "p6_chord-progression": ("runs/piano_v6r/piano_last.pt", "chord-progression"),
    "p6_twinkle-right": ("runs/piano_v6r/piano_last.pt", "twinkle-right"),
    "pn_p4_c-major-scale-both": ("checkpoints/pianist/piano-p4-corpus.pt", "c-major-scale-both"),
    "pn_p4_chord-progression": ("checkpoints/pianist/piano-p4-corpus.pt", "chord-progression"),
    "pn_p4_twinkle-right": ("checkpoints/pianist/piano-p4-corpus.pt", "twinkle-right"),
    # nocturne_4way is four policies side by side: one motion each
    "nocturne_4way__ppo": ("runs/expert_ppo_nocturne/piano_04000.pt", "nocturne-rousseau"),
    "nocturne_4way__sac": ("runs/expert_sac_nocturne/piano_last.pt", "nocturne-rousseau"),
    "nocturne_4way__warmstart": ("runs/expert_ppo_nocturne_ws/piano_last.pt", "nocturne-rousseau"),
    "nocturne_4way__p6": ("runs/piano_v6r/piano_last.pt", "nocturne-rousseau"),
}
TYPING = {  # id: (checkpoint, prompt) - typing_render.PROMPTS[j] for _p<j>
    "ty_typing_v1_it00700_p1": ("runs/typing_v1/typing_00700.pt", "and you"),
    "ty_typing_v1_it00700_p5": ("runs/typing_v1/typing_00700.pt", "hello world"),
    "ty_typing_v2_it00700_p5": ("runs/typing_v2/typing_00700.pt", "hello world"),
}
JOBS = [("chopsticks", i, dict(ckpt=c, obj=o, seed=7 + k)) for i, (c, o, k) in CHOP.items()] + \
       [("piano", i, dict(ckpt=c, piece=p)) for i, (c, p) in PIANO.items()] + \
       [("typing", i, dict(ckpt=c, prompt=p)) for i, (c, p) in TYPING.items()]


def one(job):
    task, name, kw = job
    if os.path.exists(os.path.join(BL, name + ".motion.json")): return name, "kept"
    import export_blender as EB
    try:
        EB.run_episode(task, os.path.join(ROOT, kw.pop("ckpt")), name, **kw); return name, "ok"
    except Exception as ex:                                     # one bad clip must not stop the rest
        return name, f"FAILED {type(ex).__name__}: {ex}"


def export(jobs):
    import export_blender as EB
    os.makedirs(BL, exist_ok=True)
    for t in ("chopsticks", "typing", "piano"):
        p = os.path.join(BL, f"rig_{t}.npz")
        if not os.path.exists(p): EB.export_rig(t, p)
    with Pool(jobs) as pool:
        for name, st in pool.imap_unordered(one, JOBS): print(f"export {name}: {st}", flush=True)


def licence(i, ck):
    """commercial-use status from the training data (data/LICENSES.json; strictest source wins)"""
    if i == "nocturne_4way": return "NON-COMMERCIAL (one panel is p6: music21 corpus)"
    if i in CHOP: return "attribution (grip prior from CC BY / CC BY-SA Wikimedia videos)"
    if i in TYPING: return "commercial OK (generated words, own typing corpus)"
    if "_ws" in ck or "piano_v6" in ck or "p4-corpus" in ck: return "NON-COMMERCIAL (music21 corpus incl. Essen folk)"
    if "nocturne" in ck: return "unknown (Rousseau MIDI)"
    if "expert_fe" in ck: return "NON-COMMERCIAL (FürElise, CC BY-NC 4.0)"
    if "twinkle" in ck: return "commercial OK (own pieces)"
    return "unknown"


def mp4(src, dst, wav=None):
    cmd = [FF, "-y", "-loglevel", "error", "-i", src] + (["-i", wav] if wav and os.path.exists(wav) else []) + \
          ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"] + \
          (["-c:a", "aac", "-shortest"] if wav and os.path.exists(wav) else []) + [dst]
    subprocess.run(cmd, check=True)


def pack():
    picks = json.load(open(os.path.join(ROOT, "site_picker/git_picks.json")))
    for d in ("videos", "charts", "blender"): os.makedirs(os.path.join(ARC, d), exist_ok=True)
    rr = os.path.join(ROOT, "runs/github_rerender"); rows = []
    for p in picks:
        i = p["id"]; src = os.path.join(ROOT, "site_picker", p["src"])
        if p["task"] == "Charts":
            shutil.copy2(src, os.path.join(ARC, "charts", os.path.basename(src))); rows.append((i, "charts/" + os.path.basename(src), "-", "-")); continue
        out = os.path.join(ARC, "videos", i + ".mp4"); fresh = os.path.join(rr, i + ".webm"); wav = os.path.join(rr, i + ".wav")
        if os.path.exists(fresh): mp4(fresh, out, wav); how = "re-rendered (single hand, blue links)"
        elif src.endswith(".mp4"): shutil.copy2(src, out); how = "as on the site"
        else: mp4(src, out); how = "as on the site"
        ck = (CHOP.get(i) or PIANO.get(i) or TYPING.get(i) or ("several",))[0]
        rows.append((i, "videos/" + i + ".mp4", ck, licence(i, ck) + "; " + how))
    for t in ("chopsticks", "typing", "piano"):                 # one zip per task: rig + add-on + README + motions (+ image sequences)
        kd = os.path.join(ARC, "_tmp", f"dexterity_blender_{t}"); shutil.rmtree(kd, ignore_errors=True); os.makedirs(kd)
        shutil.copy2(os.path.join(BL, f"rig_{t}.npz"), kd)
        for f in ("dexterity_addon.py", "README.md"): shutil.copy2(os.path.join(ROOT, "blender", f), kd)
        for task, name, _ in JOBS:
            mj = os.path.join(BL, name + ".motion.json")
            if task != t or not os.path.exists(mj): continue
            shutil.copy2(mj, kd); sd = os.path.join(BL, name + "_seq")
            if os.path.isdir(sd): shutil.copytree(sd, os.path.join(kd, name + "_seq"))
        z = shutil.make_archive(os.path.join(ARC, "blender", f"dexterity_blender_{t}"), "zip", os.path.dirname(kd), os.path.basename(kd))
        print("blender ->", z, f"({os.path.getsize(z) / 1e6:.1f} MB)")
    shutil.rmtree(os.path.join(ARC, "_tmp"), ignore_errors=True)
    with open(os.path.join(ARC, "index.md"), "w") as f:
        f.write("# Demo media (picked 2026-12-17)\n\nBlender: unzip a `blender/` zip, open Blender, run `dexterity_addon.py` (see its README); "
                "each `<id>.motion.json` replays the same episode as `videos/<id>.mp4`.\n\n| id | file | checkpoint | licence; source |\n|---|---|---|---|\n")
        for r in rows: f.write("| " + " | ".join(r) + " |\n")
    print("pack ->", ARC)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--only", choices=["export", "pack"])
    a = ap.parse_args()
    if a.only != "pack": export(a.jobs)
    if a.only != "export": pack()
