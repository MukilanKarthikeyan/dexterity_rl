"""Pick clips for the per-piece expert waves from FürElise (human fingering from data/furelise_notes.json).

One clip per distinct piece title, CLIP_S seconds, chosen by a sliding window that needs:
  - confident finger labels (tip within 20 mm, margin > 8 mm) on >= 92% of its notes;
  - after moving each hand by whole octaves into the Wuji reach (right 57-96, left 33-72), >= 95% of notes kept;
  - both hands playing (each >= 15% of notes), no finger used twice at one onset, <= 5 notes per hand per onset;
  - density between MIN_NPS and MAX_NPS notes/s.
Titles resembling the 20 benchmark songs (RP1M's OOD list) are excluded so the benchmark stays unseen.
Clips are ordered into waves of 12 with a spread of density (easy and hard in every wave).
FürElise is CC BY-NC 4.0: anything trained on these clips is NON-COMMERCIAL (source id "furelise").

  python src/expert_clips.py  ->  data/expert_clips.json   {name: {"notes": [[pitch, start, end, finger], ...], ...meta}}
"""
import os, re, json, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP_S, STEP_S, MIN_NPS, MAX_NPS, N_CLIPS, WAVE = 24.0, 2.0, 3.0, 9.0, 50, 12
RANGE = {"r": (57, 96), "l": (33, 72)}; CENTER = {"r": 76, "l": 52}
BENCH_WORDS = ["ismagilov", "spring sketch", "golden spider", "joseffy", "valse des dames", "kiefert", "fancy polka", "melancholie",
               "menuet du xviii", "lecocq", "le jour et la nuit", "lefebure", "apres la chass", "lindgreen", "first courtship",
               "romance oubliee", "macchi", "romanza senza", "le cosaque", "pastoral novelette", "matthey", "pensiero ostinato",
               "mayerl", "egyptian suite", "scherzo woo", "k484", "k. 484", "allegro in c major", "alemana", "okelly", "o'kelly"]


def slug(s): return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40]


def fit(notes, side):
    """octave-shift one hand's notes toward its centre, keep the finger, drop what is still out of reach"""
    if not notes: return []
    sh = 12 * int(round((CENTER[side] - float(np.median([n[0] for n in notes]))) / 12)); lo, hi = RANGE[side]
    return [(p + sh, s, e, f) for p, s, e, f in notes if lo <= p + sh <= hi]


def window_ok(ns):
    if len(ns) < MIN_NPS * CLIP_S or len(ns) > MAX_NPS * CLIP_S: return None
    conf = np.mean([(n[4] < 20) and (n[5] > 8) for n in ns])
    if conf < 0.92: return None
    r = [(n[0], n[1], n[2], n[3]) for n in ns if n[3] < 5]; l = [(n[0], n[1], n[2], n[3]) for n in ns if n[3] >= 5]
    if min(len(r), len(l)) < 0.15 * len(ns): return None
    kept = fit(r, "r") + fit(l, "l")
    if len(kept) < 0.95 * len(ns): return None
    by_on = {}
    for p, s, e, f in kept: by_on.setdefault(round(s, 2), []).append(f)
    for fs in by_on.values():
        if len(fs) != len(set(fs)) or sum(f < 5 for f in fs) > 5 or sum(f >= 5 for f in fs) > 5: return None
    return sorted(kept, key=lambda n: (n[1], n[0])), float(conf)


def main():
    d = json.load(open(os.path.join(ROOT, "data/furelise_notes.json")))
    seen, cands = set(), []
    for pc in d["pieces"]:
        title = pc["name"]; low = title.lower()
        if slug(title) in seen or any(w in low for w in BENCH_WORDS): continue
        ns = sorted(pc["notes"], key=lambda n: n[1]); best = None
        if not ns: continue
        t = ns[0][1]
        while t + CLIP_S <= ns[-1][1]:
            w = [n for n in ns if t <= n[1] < t + CLIP_S - 0.1]
            res = window_ok(w)
            if res and (best is None or res[1] > best[2]): best = (t, res[0], res[1])
            t += STEP_S
        if best is None: continue
        t0, kept, conf = best
        notes = [[int(p), round(s - t0, 4), round(min(e, t0 + CLIP_S) - t0 - 0.03, 4), int(f)] for p, s, e, f in kept]
        notes = [n for n in notes if n[2] > n[1] + 0.03]
        seen.add(slug(title))
        cands.append(dict(name=f"fe{pc['piece_id']}-{slug(title)}", title=title, composer=pc["composer"], subject=pc["subject_id"],
                          start_s=round(t0, 2), nps=round(len(notes) / CLIP_S, 2), confident=round(conf, 3), notes=notes))
    # waves: sort by density, deal round-robin so each wave of 12 spans easy to hard
    cands.sort(key=lambda c: c["nps"]); cands = cands[:max(N_CLIPS, 0)] if len(cands) <= N_CLIPS else \
        [cands[i] for i in np.linspace(0, len(cands) - 1, N_CLIPS).round().astype(int)]
    nw = max(1, len(cands) // WAVE); order = []                      # 50 clips -> 4 waves of 12-13
    for w in range(nw): order += cands[w::nw]
    out = {}
    for i, c in enumerate(order): c["wave"] = i * nw // len(order) + 1; out[c.pop("name")] = c
    json.dump(out, open(os.path.join(ROOT, "data/expert_clips.json"), "w"))
    for k, c in out.items(): print(f"wave {c['wave']}  {k:55s} {c['nps']:4.1f} notes/s  conf {c['confident']:.2f}  {c['composer']}")
    print(len(out), "clips")


if __name__ == "__main__": main()
