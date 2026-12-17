"""HTML for the results page's checkpoint section: every registered checkpoint, then every training folder holding weights.

  python src/checkpoint_table.py > /tmp/ck.html
"""
import os, re, glob, json, html, datetime as dt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WT = os.path.join(ROOT, ".claude/worktrees/grip-ablation")        # the grip-ablation session's runs
HOME = os.path.expanduser("~")
e = html.escape


def mb(b): return f"{b / 1e6:.1f} MB" if b < 1e9 else f"{b / 1e9:.2f} GB"
def disp(p): return "~" + p[len(HOME):] if p.startswith(HOME) else p


def ev(c):
    v = c.get("eval") or {}
    if "success" in v: return f"{v['success']:.0%} success, {v.get('episodes', '?')} episodes"
    if "carrom" in v:
        f = lambda g: v[g].get("success", v[g].get("rate")) if isinstance(v[g], dict) else v[g]
        try: return f"carrom {f('carrom'):.0%}, football {f('football'):.0%}"
        except Exception: return "carrom and football eval"
    if c["task"] == "typing":
        run = c["source"].split("/")[1]; rs = sorted(glob.glob(os.path.join(ROOT, "runs", run, "renders", "it*", "summary.json")))
        if rs:
            r = json.load(open(rs[-1]))["results"]; n = sum(x["chars"] for x in r); k = sum(x["correct"] for x in r); p = sum(x["presses"] for x in r)
            return f"{k:.0f}/{n:.0f} characters on {len(r)} test prompts, {k / max(p, 1):.0%} of presses correct, {sum(x['wpm'] for x in r) / len(r):.0f} wpm"
    if c["task"] == "pianist":
        run = c["source"].split("/")[1]; s = os.path.join(ROOT, "runs", run, "renders", "final", "summary.json")
        if os.path.exists(s):
            j = json.load(open(s)); h = j.get("heldout_f1")
            return f"F1 {j['mean_f1']:.2f} on RoboPianist's 8 pieces" + (f", {h:.2f} on held-out music" if h is not None else "")
    return "–"


def registered():
    m = json.load(open(os.path.join(ROOT, "checkpoints/MANIFEST.json")))["checkpoints"]
    rows = []
    for c in m:
        steps = f"{c['steps'] / 1e6:.1f}M" if c.get("steps") else (f"iter {c['iter']}" if c.get("iter") else "–")
        lic = {"yes": "Commercial OK", "attribution": "Commercial OK with attribution", "no": "<b>Non-commercial</b> (research only)"}.get(
            c.get("commercial_use"), "<b>Unknown</b>: check before commercial use")
        rows.append(f"<tr><td data-l='Task'>{e(c['task'])}</td><td data-l='Tag'><code>{e(c['tag'])}</code></td><td data-l='Licence'>{lic}</td>"
                    f"<td data-l='File'><code>{e(disp(os.path.join(ROOT, c['file'])))}</code></td><td data-l='Size' class='n'>{mb(c['bytes'])}</td>"
                    f"<td data-l='Steps' class='n'>{steps}</td><td data-l='Evaluation'>{e(ev(c))}</td>"
                    f"<td data-l='Source'><code>{e(c['source'])}</code></td><td data-l='Notes'>{e(c.get('notes') or '')}</td></tr>")
    return len(m), ("<table class='stack'><thead><tr><th>Task</th><th>Tag</th><th>Licence</th><th>File</th><th class='n'>Size</th><th class='n'>Steps</th>"
                    "<th>Evaluation</th><th>Copied from</th><th>Notes</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def folders():
    dirs = {}
    for base in (os.path.join(ROOT, "runs"), os.path.join(WT, "runs")):
        for p in glob.glob(os.path.join(base, "**", "*.pt"), recursive=True): dirs.setdefault(os.path.dirname(p), []).append(p)
    rows = []; tot_n = tot_b = 0
    for d in sorted(dirs, key=lambda d: (WT in d, d)):
        fs = dirs[d]; b = sum(os.path.getsize(f) for f in fs); tot_n += len(fs); tot_b += b
        names = [os.path.basename(f) for f in fs]
        its = sorted(int(m.group(1)) for n in names if (m := re.search(r"_(\d+)\.pt$", n)))
        named = sorted(n for n in names if not re.search(r"_\d+\.pt$", n))
        newest = max(os.path.getmtime(f) for f in fs); oldest = min(os.path.getmtime(f) for f in fs)
        when = f"{dt.datetime.fromtimestamp(oldest):%b %d %H:%M} – {dt.datetime.fromtimestamp(newest):%b %d %H:%M}"
        rng = f"{len(its)} numbered, iter {its[0]}–{its[-1]}" if its else "–"
        sess = "grip-ablation session" if WT in d else ""
        rows.append(f"<tr><td data-l='Folder'><code>{e(disp(d))}/</code>{'<br><span class=cap>' + sess + '</span>' if sess else ''}</td>"
                    f"<td data-l='Files' class='n'>{len(fs)}</td><td data-l='Range'>{rng}</td>"
                    f"<td data-l='Named'>{', '.join('<code>' + e(n) + '</code>' for n in named) or '–'}</td>"
                    f"<td data-l='Size' class='n'>{mb(b)}</td><td data-l='Saved'>{when}</td></tr>")
    return tot_n, tot_b, len(dirs), ("<table class='stack'><thead><tr><th>Folder</th><th class='n'>Files</th><th>Numbered checkpoints</th>"
                                     "<th>Named checkpoints</th><th class='n'>Size</th><th>Saved between</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


if __name__ == "__main__":
    nr, reg = registered(); n, b, nd, fol = folders()
    print(f"""<h3 style="margin-top:8px">Registered checkpoints ({nr})</h3>
<p class="cap">The tagged copies to use. Paths are on the training machine; each <code>.pt</code> has a <code>.json</code> record beside it, and all are listed in <code>~/dexterity_rl/checkpoints/MANIFEST.json</code>. Licence is the strictest licence among a model's training data (<code>data/LICENSES.json</code>): every model may be used for research; non-commercial ones (trained on music21's corpus, which includes the Essen folk songs licensed for non-commercial use only) may not be used commercially.</p>
<div class="scroll">{reg}</div>
<h3 style="margin-top:24px">Every checkpoint saved during training ({n} files in {nd} folders, {mb(b)})</h3>
<p class="cap">Raw training outputs, not copied or tagged. Numbered files are <code>&lt;prefix&gt;_&lt;iteration&gt;.pt</code> (for example <code>teacher_03700.pt</code>, <code>piano_02600.pt</code>); <code>*_last.pt</code> is the final weights of a run and <code>*_best.pt</code> its best training success. Weights are not in git. Listed {dt.datetime.now():%b %d %H:%M} PST.</p>
<div class="scroll">{fol}</div>""")
