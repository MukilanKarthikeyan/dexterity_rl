"""Training music for the pianist from music21's bundled corpus (public-domain works; each encoding keeps its own licence).

Sources and how they become two-hand piano parts:
  chorales  Bach's four-part chorales: soprano + alto -> right hand, tenor + bass -> left hand
  piano     real keyboard music (Joplin, Chopin, Clara Schumann, C. P. E. Bach, Beach, songs' piano parts): upper staff -> right,
            lower staff -> left
  quartets  Haydn / Mozart / Beethoven string quartets reduced like the chorales (harder: dense and fast)
  folk      folk-song and fiddle-tune melodies (Essen, O'Neill, Ryan's Mammoth): one hand alone
Each hand is moved by octaves into the Wuji hands' reach, chords are trimmed to what one hand can span (5 notes, about two
white keys of stretch beyond the natural hand), and fingering comes from piano_fingering. Timing is kept in quarter notes with a
playable tempo per piece; the environment cuts a random 8 s window at reset. About 10% of pieces are held out as a test set.
RoboPianist's 8 pieces are not in this corpus.

Writes data/piano_corpus.json.  Run:  python src/piano_corpus.py [--max_per_source N]
"""
import os, json, zlib, argparse, numpy as np
import piano_fingering as PF

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RANGE = {"r": (57, 96), "l": (33, 72)}           # reachable keys for each hand (wrist slide ±0.3 m around E5 / E3)
CENTER = {"r": 74, "l": 52}
PIANO = ["chopin/", "joplin/", "beach/", "schumann_clara/polonaise", "cpebach/", "johnson_j_r/", "schubert/Lindenbaum",
         "schumann_robert/dichterliebe", "liliuokalani/"]
QUARTETS = ["haydn/", "mozart/", "beethoven/opus18"]
FOLK = ["essenFolksong/", "oneills1850/", "ryansMammoth/", "airdsAirs/"]


def part_notes(part):
    """-> [(midi, start_ql, end_ql)] of a part (ties merged, grace notes dropped)"""
    out = []
    for n in part.stripTies().flatten().notes:
        if n.duration.isGrace or n.quarterLength <= 0: continue
        s = float(n.offset); e = s + float(n.quarterLength)
        for p in (n.pitches if n.isChord else [n.pitch]): out.append((int(p.midi), s, e))
    return out


def fit(notes, side):
    """move a hand's notes by whole octaves toward its centre, drop what is still out of reach"""
    if not notes: return []
    med = float(np.median([p for p, *_ in notes])); sh = 12 * int(round((CENTER[side] - med) / 12))
    lo, hi = RANGE[side]
    return [(p + sh, s, e) for p, s, e in notes if lo <= p + sh <= hi]


def split_score(sc, kind):
    """-> right, left note lists (quarter-note timing) or None"""
    parts = list(sc.parts)
    if kind in ("chorales", "quartets"):
        if len(parts) != 4: return None
        P = [part_notes(p) for p in parts]
        return P[0] + P[1], P[2] + P[3]
    if kind == "piano":
        ks = [p for p in parts if "piano" in (p.partName or "").lower() or p.__class__.__name__ == "PartStaff"] or parts
        if len(ks) < 2: return None
        return part_notes(ks[-2]), part_notes(ks[-1])
    if kind == "folk":
        return part_notes(parts[0]) if parts else part_notes(sc), []


def tempo_for(notes):
    """seconds per quarter note: the 10th-percentile gap between onsets becomes ~0.18 s, within 0.35-1.2 s per quarter"""
    on = np.unique(np.round([s for _, s, _ in notes], 4))
    if len(on) < 3: return 0.6
    q10 = float(np.percentile(np.diff(on), 10))
    return float(np.clip(0.18 / max(q10, 1e-3), 0.35, 1.2))


def build(max_per_source=0):
    from music21 import corpus
    paths = [str(p) for p in corpus.getPaths()]
    plan = [("chorales", [p for p in paths if "/corpus/bach/" in p and "bwv" in os.path.basename(p)])]
    plan += [("piano", [p for p in paths if any(f"/corpus/{k}" in p for k in PIANO)])]
    plan += [("quartets", [p for p in paths if any(f"/corpus/{k}" in p for k in QUARTETS) and p.endswith((".mxl", ".xml"))])]
    plan += [("folk", [p for p in paths if any(f"/corpus/{k}" in p for k in FOLK)])]
    out = []; cap = dict(folk=1500)                      # folk tunes are plentiful: cap them so they don't dominate
    for kind, ps in plan:
        n0 = len(out)
        if kind == "folk": ps = sorted(ps, key=lambda p: zlib.crc32(p.encode()))       # mix the collections
        for path in ps[:max_per_source or None]:
            if kind in cap and len(out) - n0 >= cap[kind]: break
            try: obj = corpus.parse(path)
            except Exception as ex: print("skip", path, type(ex).__name__, flush=True); continue
            scores = list(obj.scores) if obj.__class__.__name__ == "Opus" else [obj]       # abc books hold many tunes
            for k, sc in enumerate(scores):
                try: sp = split_score(sc, kind)
                except Exception as ex: sp = None
                if not sp: continue
                rn, ln = fit(sp[0], "r"), fit(sp[1], "l")
                if kind == "folk" and zlib.crc32(f"{path}{k}".encode()) % 4 == 0: ln, rn = fit(sp[0], "l"), []   # some melodies in the left hand
                if len(rn) + len(ln) < 12: continue
                spq = tempo_for(rn + ln)
                notes = PF.finger_piece(rn, ln)
                name = os.path.relpath(path, path.split("/corpus/")[0] + "/corpus") + (f"#{k}" if len(scores) > 1 else "")
                test = zlib.crc32(name.encode()) % 10 == 0
                out.append(dict(name=name, kind=kind, test=test, sec_per_q=round(spq, 3),
                                notes=[(int(p), round(s, 4), round(e, 4), int(f)) for p, s, e, f in notes]))
        print(f"{kind}: {len(out) - n0} pieces", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--max_per_source", type=int, default=0); a = ap.parse_args()
    C = build(a.max_per_source)
    os.makedirs(os.path.join(R, "data"), exist_ok=True)
    json.dump(C, open(os.path.join(R, "data", "piano_corpus.json"), "w"))
    n = sum(len(c["notes"]) for c in C)
    print(f"{len(C)} pieces, {n} notes, {sum(c['test'] for c in C)} held out")
