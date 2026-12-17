"""Full-tempo piano benchmark on RP1M's 20 out-of-distribution songs (GiantMIDI-Piano), CPU only.

Why: our quick held-out check (4 excerpts x 12 s at 1.4x slower than written) is easier and noisier than the literature's.
RP1M (Zhao et al., CoRL 2024, Table 10) scores multi-song policies on 20 GiantMIDI-Piano songs, 27.5 s each, at the recorded
tempo. This builds those clips and scores our checkpoints on them, so numbers can sit next to RP1M's (0.19-0.32 at 12-150
training songs) and OmniPianist's (0.55 on 100 songs).

Clip: the first 27.5 s after the first note, at the recorded tempo (the papers don't say which chunk they evaluate; chunk 0
is the natural reading of "chunk every 550 steps"). Sustain pedal is ignored (we have no pedal; neither paper scores it).
Hands: GiantMIDI has no hand split, so each onset group is split by pitch at the point that keeps each hand nearest its
running centre (at most 5 notes and an octave + a 3rd per hand). Fingering: our annotator (src/piano_fingering.py).
Two variants:
  asis  every note at its written pitch. Notes outside a Wuji hand's reach (right 57-96, left 33-72) or beyond its span
        stay in the score (they count as misses), so this is the literature-comparable number.
  wuji  each hand moved by whole octaves into its reach, notes still out of reach or unfingerable dropped, as our training
        corpus does. It measures playing skill without the embodiment's reach limit.
F1 is ours: per piece over (key, control step) pairs, then averaged over pieces (RP1M's exact averaging isn't stated).

Licence: GiantMIDI-Piano is CC BY 4.0 (Kong et al. 2020), transcribed from YouTube recordings. Evaluation only here, not
training data (data/LICENSES.json: giantmidi).

  python src/piano_bench.py build                       -> data/piano_bench_rp1m20.json
  python src/piano_bench.py eval --ckpt A.pt [--ckpt B.pt] [--procs 3] [--variant asis,wuji]
                                                         -> reports/piano/bench/<name>.json and a table on stdout
"""
import os, sys, json, zipfile, argparse, tempfile, unicodedata, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
ZIP = os.path.join(ROOT, "third_party_dl/giantmidi/midis_v1.2.zip")
OUT = os.path.join(ROOT, "data/piano_bench_rp1m20.json")
CLIP_S = 27.5
RP1M_OOD = ["IsmagilovTimurSpringSketches", "JohnsonCharlesLeslieGoldenSpiderRag", "JoseffyRafaelValseDesDames", "KiefertCarlPastoral",
            "KleberHenryTheFancyPolka", "KockKarlMelancholie", "LackTheodoreMenuetDuXviiimeSiecleOp36", "LecocqCharlesLeJourEtLaNuit",
            "LefebureWelyLouisJamesAlfredApresLaChass", "LindgreenCharlesFirstCourtship", "LisztFranzRomanceOublieeS527",
            "MacchiClaudioRomanzaSenzaParole1", "MarcouPaulLeCosaqueOp15", "MasonWilliamAPastoralNovelette", "MattheyUlissePensieroOstinato",
            "MayerlBillyJosephEgyptianSuite", "MendelssohnFelixScherzoWoo2", "MozartWolfgangAmadeusAllegroInCMajorK484",
            "NegriCesareAlemanaDamore", "OkellyJosephEn1795Op52"]      # RP1M Table 10 (GiantMIDI-<id>-v0)
RANGE = {"r": (57, 96), "l": (33, 72)}


def norm(s): return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def find(names, key):
    k = norm(key); stem = lambda n: norm(os.path.basename(n).rsplit(",", 1)[0])          # drop the YouTube id
    exact = [n for n in names if stem(n) == k]
    return exact or [n for n in names if stem(n).startswith(k)]


def split_hands(notes):
    """[(pitch, s, e)] -> right, left: per onset group, the split point keeping each hand nearest its running centre"""
    import piano_fingering as PF
    idx = sorted(range(len(notes)), key=lambda i: (notes[i][1], notes[i][0])); R, L = [], []
    cr, cl = 74.0, 52.0; g = []
    def flush():
        nonlocal cr, cl
        ps = sorted(g, key=lambda i: notes[i][0]); best = None
        for j in range(len(ps) + 1):
            lo, hi = [notes[i][0] for i in ps[:j]], [notes[i][0] for i in ps[j:]]
            c = sum(abs(p - cl) for p in lo) + sum(abs(p - cr) for p in hi)
            c += 50 * (max(0, len(lo) - 5) + max(0, len(hi) - 5)) + 5 * (int(bool(lo) and max(lo) - min(lo) > 16) + int(bool(hi) and max(hi) - min(hi) > 16))
            if best is None or c < best[0]: best = (c, j)
        j = best[1]; L.extend(ps[:j]); R.extend(ps[j:])
        if j: cl = 0.7 * cl + 0.3 * float(np.mean([notes[i][0] for i in ps[:j]]))
        if j < len(ps): cr = 0.7 * cr + 0.3 * float(np.mean([notes[i][0] for i in ps[j:]]))
        if cr - cl < 7: m = (cr + cl) / 2; cr, cl = m + 3.5, m - 3.5
    for i in idx:
        if g and notes[i][1] - notes[g[0]][1] > 0.03: flush(); g = []
        g.append(i)
    if g: flush()
    return [notes[i] for i in R], [notes[i] for i in L]


def finger_all(rn, ln):
    """fingering that keeps every note: the annotator's finger where it has one, else the note's rank in its chord"""
    import piano_fingering as PF
    out = []
    for side, ns, base in (("r", rn, 0), ("l", ln, 5)):
        fs = PF.finger_hand(ns, side) if ns else []
        for (p, s, e), f in zip(ns, fs): out.append((p, s, e, base + (f if f >= 0 else 0)))
    return sorted(out, key=lambda n: (n[1], n[0]))


def build():
    import piano_music as PM, piano_corpus as PC, piano_fingering as PF
    z = zipfile.ZipFile(ZIP); names = [n for n in z.namelist() if n.endswith(".mid")]; songs = []
    with tempfile.TemporaryDirectory() as td:
        for key in RP1M_OOD:
            hits = find(names, key); assert len(hits) == 1, (key, hits)
            p = os.path.join(td, "x.mid"); open(p, "wb").write(z.read(hits[0]))
            allnotes = [(n[0], n[1], n[2]) for n in PM.read_midi(p) if 21 <= n[0] <= 108]
            t0 = min(s for _, s, _ in allnotes)
            clip = [(pp, s - t0, min(e, t0 + CLIP_S) - t0) for pp, s, e in allnotes if t0 <= s < t0 + CLIP_S]
            clip = [(pp, s, max(e, s + 0.05)) for pp, s, e in clip]
            rn, ln = split_hands(clip)
            asis = finger_all(rn, ln)
            reach = np.mean([RANGE["r" if f < 5 else "l"][0] <= pp <= RANGE["r" if f < 5 else "l"][1] for pp, _, _, f in asis])
            wuji = PF.finger_piece(PC.fit(rn, "r"), PC.fit(ln, "l"))
            songs.append(dict(id=key, file=os.path.basename(hits[0]), seconds=CLIP_S, notes_asis=len(asis), notes_per_s=len(asis) / CLIP_S,
                              reachable_share=float(reach), wuji_kept_share=len(wuji) / max(1, len(asis)),
                              right_share=len(rn) / max(1, len(clip)), asis=asis, wuji=wuji))
            print(f"{key:45s} {len(asis):4d} notes ({len(asis) / CLIP_S:4.1f}/s), in Wuji reach {reach:4.0%}, wuji variant keeps {len(wuji) / max(1, len(asis)):4.0%}")
    json.dump(dict(about=__doc__.split("\n\n")[0], source="GiantMIDI-Piano v1.2 (CC BY 4.0), RP1M Table 10 song list",
                   clip_s=CLIP_S, songs=songs), open(OUT, "w"))
    print(f"wrote {OUT}: {len(songs)} songs, median {np.median([s['notes_per_s'] for s in songs]):.1f} notes/s, "
          f"mean in-reach {np.mean([s['reachable_share'] for s in songs]):.0%}")


def _eval_one(args):
    ckpt, variant, song = args
    import torch; torch.set_num_threads(1)
    import piano_env as PE
    from piano_render import play
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("algo") == "sac":
        from piano_sac import load_actor; pol = load_actor(ckpt, torch.device("cpu"))
    else:
        from flick_games import load_policy; pol = load_policy(ckpt, torch.device("cpu"))
    env = PE.PianoEnv(seed=0, render=False, reward_v=ck.get("reward_v", "p1"), weighted=ck.get("weighted", False), obs_v=ck.get("obs_v", "grid"))
    notes = [tuple(n) for n in song[variant]]
    if not notes: return ckpt, variant, song["id"], None
    info, _ = play(env, pol, notes)
    return ckpt, variant, song["id"], {k: float(v) for k, v in info.items() if np.isscalar(v)}


def evaluate(ckpts, procs, variants):
    import multiprocessing as mp
    B = json.load(open(OUT)); jobs = [(c, v, s) for c in ckpts for v in variants for s in B["songs"]]
    with mp.get_context("spawn").Pool(procs) as pool: res = pool.map(_eval_one, jobs, chunksize=1)
    os.makedirs(os.path.join(ROOT, "reports/piano/bench"), exist_ok=True); table = []
    for c in ckpts:
        name = os.path.relpath(c, ROOT).replace("/", "_").replace(".pt", "")
        per = {v: {sid: r for cc, vv, sid, r in res if cc == c and vv == v and r} for v in variants}
        summ = {v: dict(mean_f1=float(np.mean([r["f1"] for r in per[v].values()])), precision=float(np.mean([r["precision"] for r in per[v].values()])),
                        recall=float(np.mean([r["recall"] for r in per[v].values()])), songs=len(per[v])) for v in variants if per[v]}
        json.dump(dict(ckpt=os.path.relpath(c, ROOT), bench="rp1m20", clip_s=CLIP_S, summary=summ, per_song=per),
                  open(os.path.join(ROOT, "reports/piano/bench", name + ".json"), "w"), indent=1)
        table.append((os.path.relpath(c, ROOT), summ))
    print("| checkpoint | " + " | ".join(f"{v} F1 (P / R)" for v in variants) + " |")
    print("|---|" + "---|" * len(variants))
    for c, s in table:
        print(f"| {c} | " + " | ".join(f"{s[v]['mean_f1']:.3f} ({s[v]['precision']:.2f} / {s[v]['recall']:.2f})" if v in s else "–" for v in variants) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "eval"]); ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--procs", type=int, default=3); ap.add_argument("--variant", default="asis,wuji"); a = ap.parse_args()
    if a.cmd == "build": build()
    else: evaluate([os.path.abspath(c) for c in a.ckpt], a.procs, a.variant.split(","))
