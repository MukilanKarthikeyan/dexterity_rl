"""Tagged checkpoint registry, kept apart from runs/.

checkpoints/<task>/<tag>.pt    a copy of the trained file, read-only
checkpoints/<task>/<tag>.json  task, tag, source, sha256, steps, inputs, evaluation summary, notes
checkpoints/MANIFEST.json      every entry;  checkpoints/README.md  the same as a table

A tag is never overwritten: register a new tag instead (e.g. teacher-v5).
Licences: --data names the training-data sources (ids in data/LICENSES.json; base-sim is always added), stored in
checkpoints/LICENSES.json. Each model's commercial-use status is the strictest of its sources (no > unknown > attribution > yes)
and is shown in MANIFEST.json and README.md.  Usage:
  python src/ckpt_registry.py register --task chopsticks --tag teacher-v4 --src runs/teacher_v4/teacher_last.pt --eval runs/eval_teacher_v4/eval.json --data generated,chopstick-videos --notes "..."
  python src/ckpt_registry.py licences       (commercial-use status of every checkpoint)
  python src/ckpt_registry.py list
"""
import os, sys, json, shutil, hashlib, argparse, datetime, stat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, "checkpoints")
DATA_LIC = os.path.join(ROOT, "data", "LICENSES.json"); CK_LIC = os.path.join(REG, "LICENSES.json")
RANK = ["yes", "attribution", "unknown", "no"]
LABEL = {"yes": "commercial OK", "attribution": "commercial OK with attribution", "unknown": "UNKNOWN: check before commercial use",
         "no": "NON-COMMERCIAL (research only)"}
TASKS = ["chopsticks", "flicking", "typing", "pianist", "scissors", "nut-bolt", "juggling"]   # roadmap order


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def eval_summary(path):
    if not path or not os.path.exists(path): return None
    e = json.load(open(path))
    if "per_object" in e:   # chopstick evaluate.py
        return dict(file=os.path.relpath(path, ROOT), episodes=e["episodes"], success=e["success"], drop_chopstick=e["drop_chopstick"],
                    drop_object=e["drop_object"], per_object={k: round(v["success"], 3) for k, v in e["per_object"].items()})
    if "results" in e:      # flick_games.py
        return dict(file=os.path.relpath(path, ROOT), **{k: dict(success=round(v["success"], 3), episodes=v["episodes"]) for k, v in e["results"].items()})
    return dict(file=os.path.relpath(path, ROOT))


def licence_of(key):
    """-> (status, sources) for 'task/tag'; status 'unknown' if the checkpoint has no recorded sources"""
    srcs = json.load(open(CK_LIC))["checkpoints"].get(key) if os.path.exists(CK_LIC) else None
    if not srcs: return "unknown", []
    known = json.load(open(DATA_LIC))["sources"]
    return max((known.get(x, {}).get("commercial", "unknown") for x in srcs), key=RANK.index), srcs


def record_sources(key, data):
    known = json.load(open(DATA_LIC))["sources"]
    srcs = ["base-sim"] + [x for x in data.split(",") if x and x != "base-sim"]
    bad = [x for x in srcs if x not in known]
    if bad: raise SystemExit(f"unknown data source(s) {bad}: add them to data/LICENSES.json first")
    L = json.load(open(CK_LIC)) if os.path.exists(CK_LIC) else dict(checkpoints={})
    L["checkpoints"][key] = srcs; json.dump(L, open(CK_LIC, "w"), indent=1)


def register(task, tag, src, notes="", eval_path=None, inputs=None, data=None):
    assert task in TASKS, f"task must be one of {TASKS}"
    if data is None: print("warning: no --data given, so this checkpoint's licence is UNKNOWN until its sources are added to checkpoints/LICENSES.json")
    d = os.path.join(REG, task); os.makedirs(d, exist_ok=True)
    dst, meta_p = os.path.join(d, tag + ".pt"), os.path.join(d, tag + ".json")
    if os.path.exists(dst): raise SystemExit(f"{task}/{tag} already exists; tags are immutable, use a new tag")
    src = os.path.join(ROOT, src) if not os.path.isabs(src) else src
    shutil.copy2(src, dst); os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    import torch
    ck = torch.load(dst, map_location="cpu", weights_only=False)
    meta = dict(task=task, tag=tag, file=os.path.relpath(dst, ROOT), source=os.path.relpath(src, ROOT), sha256=sha256(dst),
                bytes=os.path.getsize(dst), registered=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                steps=ck.get("steps"), iter=ck.get("iter", ck.get("round")), obs_dim=ck.get("obs_dim", ck.get("prop_dim")), act_dim=ck.get("act_dim"),
                curriculum={k: ck[k] for k in ("lift_target", "spawn_r", "prec") if k in ck}, inputs=inputs,
                params=sum(v.numel() for k, v in ck["model"].items() if not k.startswith(("norm.", "p_mean", "p_std"))),
                eval=eval_summary(eval_path), notes=notes)
    json.dump(meta, open(meta_p, "w"), indent=1); os.chmod(meta_p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if data is not None: record_sources(f"{task}/{tag}", data)
    write_index(); print("registered", meta["file"], meta["sha256"][:12]); return meta


def entries():
    out = []
    for t in TASKS:
        d = os.path.join(REG, t)
        if os.path.isdir(d): out += [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")]
    return out


def write_index():
    E = entries(); os.makedirs(REG, exist_ok=True)
    for p in ("MANIFEST.json", "README.md"):
        q = os.path.join(REG, p)
        if os.path.exists(q): os.chmod(q, 0o644)
    for e in E:
        st, srcs = licence_of(f"{e['task']}/{e['tag']}"); e["data_sources"], e["commercial_use"] = srcs, st
    json.dump(dict(roadmap=TASKS, licences="commercial_use is the strictest licence among data_sources (data/LICENSES.json)",
                   checkpoints=E), open(os.path.join(REG, "MANIFEST.json"), "w"), indent=1)
    L = ["# Checkpoints", "", "Tagged, read-only copies of trained policies, one folder per task in roadmap order: " + " → ".join(TASKS) + ".",
         "Tags are never overwritten. Each `.pt` has a `.json` beside it with its source run, SHA-256, step count, inputs and evaluation.",
         "Licence: the strictest licence among the model's training data (sources and their licences in `data/LICENSES.json`, per model in",
         "`checkpoints/LICENSES.json`). Every model here may be used for research; NON-COMMERCIAL ones may not be used commercially.", "",
         "| Task | Tag | Licence | Inputs | Steps | Params | Evaluation | Notes |", "|---|---|---|---|---|---|---|---|"]
    for e in E:
        ev = e.get("eval") or {}
        evs = (f"{ev['success']:.0%} success, {ev['episodes']} ep" if "success" in ev else
               "; ".join(f"{k} {v['success']:.0%}" for k, v in ev.items() if isinstance(v, dict) and "success" in v) or "–")
        L.append(f"| {e['task']} | `{e['tag']}` | {LABEL[e['commercial_use']]} | {e.get('inputs') or '–'} | {e['steps'] or '–'} | {e['params']:,} | {evs} | {e['notes']} |")
    open(os.path.join(REG, "README.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register"); r.add_argument("--task", required=True); r.add_argument("--tag", required=True); r.add_argument("--src", required=True)
    r.add_argument("--notes", default=""); r.add_argument("--eval", default=None); r.add_argument("--inputs", default=None)
    r.add_argument("--data", default=None, help="comma-separated training-data source ids from data/LICENSES.json")
    sub.add_parser("list"); sub.add_parser("licences"); sub.add_parser("index")
    a = ap.parse_args()
    if a.cmd == "register": register(a.task, a.tag, a.src, a.notes, a.eval, a.inputs, a.data)
    elif a.cmd == "index": write_index()
    elif a.cmd == "licences":
        for e in entries():
            st, srcs = licence_of(f"{e['task']}/{e['tag']}"); print(f"{e['task']:11s} {e['tag']:26s} {LABEL[st]:34s} {','.join(srcs)}")
    else:
        for e in entries(): print(f"{e['task']:11s} {e['tag']:26s} {e['file']}  {e['sha256'][:12]}")
