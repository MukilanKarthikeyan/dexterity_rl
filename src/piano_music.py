"""Music for the piano task: notes as (midi pitch, start s, end s, finger), finger 0-4 = right thumb..pinky, 5-9 = left
thumb..pinky (RoboPianist's convention).

- read_midi(): a small standard-MIDI-file reader (formats 0/1, tempo map), so no note_seq dependency
- PIECES: RoboPianist's built-in evaluation pieces (music/library.py, Apache-2.0) with their annotated fingering, including the
  two Rousseau snippets shipped in its repo (used there with Rousseau's permission)
- random_exercise(): training music, two-hand five-finger exercises with position shifts, black keys, chords and rests
- roll(): notes -> per-control-step targets (which keys down, which finger on which key)
"""
import os, json, struct, numpy as np
from piano_scene import LOWEST_MIDI, NUM_KEYS, KEY_BLACK, is_black

RP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party_dl", "robopianist", "robopianist", "music", "data", "rousseau")


# ---------------- MIDI ----------------
def _varlen(b, i):
    v = 0
    while True:
        c = b[i]; i += 1; v = (v << 7) | (c & 0x7F)
        if not c & 0x80: return v, i


def read_midi(path):
    """-> sorted list of (pitch, start s, end s, velocity)"""
    b = open(path, "rb").read(); assert b[:4] == b"MThd"
    fmt, ntrk, div = struct.unpack(">HHH", b[8:14]); i = 8 + struct.unpack(">I", b[4:8])[0]
    events, tempos = [], [(0, 500000)]
    for _ in range(ntrk):
        assert b[i:i + 4] == b"MTrk"; n = struct.unpack(">I", b[i + 4:i + 8])[0]; j, end = i + 8, i + 8 + n; t = 0; run = None
        while j < end:
            dt, j = _varlen(b, j); t += dt; st = b[j]
            if st == 0xFF:
                typ = b[j + 1]; ln, j = _varlen(b, j + 2)
                if typ == 0x51: tempos.append((t, int.from_bytes(b[j:j + 3], "big")))
                j += ln; continue
            if st in (0xF0, 0xF7): ln, j = _varlen(b, j + 1); j += ln; continue
            if st & 0x80: run = st; j += 1
            kind, nd = run & 0xF0, (1 if (run & 0xF0) in (0xC0, 0xD0) else 2)
            data = b[j:j + nd]; j += nd
            if kind in (0x80, 0x90): events.append((t, kind == 0x90 and data[1] > 0, data[0], data[1]))
        i = end
    tempos.sort()

    def sec(tick):
        s, last_t, us = 0.0, 0, 500000
        for tt, u in tempos:
            if tt >= tick: break
            s += (tt - last_t) * us / div / 1e6; last_t, us = tt, u
        return s + (tick - last_t) * us / div / 1e6
    on, notes = {}, []
    for t, is_on, p, v in sorted(events, key=lambda e: (e[0], e[1])):
        if is_on: on.setdefault(p, []).append((t, v))
        elif on.get(p): t0, v0 = on[p].pop(0); notes.append((p, sec(t0), sec(t), v0))
    return sorted(notes, key=lambda n: (n[1], n[0]))


# ---------------- RoboPianist pieces ----------------
def _scale_one(pitches, fing_f, fing_b, octave=6, dur=0.5):
    n = [(12 * octave + pitches[i], i * dur, (i + 1) * dur, fing_f[i]) for i in range(8)]
    n += [(12 * octave + pitches[7 - i - 1], (8 + i) * dur, (9 + i) * dur, fing_b[i]) for i in range(7)]
    return n


def _scale_two(pitches, rf, lf, rb, lb, lo=4, ro=6, dur=0.5):
    n = []
    for i in range(8): n += [(12 * ro + pitches[i], i * dur, (i + 1) * dur, rf[i]), (12 * lo + pitches[i], i * dur, (i + 1) * dur, lf[i])]
    for i in range(7):
        n += [(12 * ro + pitches[7 - i - 1], (8 + i) * dur, (9 + i) * dur, rb[i]), (12 * lo + pitches[7 - i - 1], (8 + i) * dur, (9 + i) * dur, lb[i])]
    return n


C_MAJ, D_MAJ = [0, 2, 4, 5, 7, 9, 11, 12], [2, 4, 6, 7, 9, 11, 13, 14]
TWINKLE_FING = [1, 9, 5, 0, 3, 6, 3, 8, 4, 5, 4, 8, 3, 6, 4, 8, 3, 5, 3, 6, 5, 2, 6, 2, 1, 8, 2, 1, 2, 1, 6, 2, 0, 9]
NOCTURNE_FING = None      # filled from robopianist/music/library.py at import (long list)


def _nocturne_fingering():
    src = open(os.path.join(RP, "..", "..", "library.py")).read()
    blk = src[src.index("def nocturne_rousseau"):]; blk = blk[blk.index("FINGERING = [") + 13:]; blk = blk[:blk.index("]")]
    return [int(x.split("#")[0]) for x in blk.replace("\n", ",").split(",") if x.split("#")[0].strip()]


def _with_fingering(notes, fing):
    notes = sorted(notes, key=lambda n: n[1]); assert len(notes) == len(fing), (len(notes), len(fing))
    return [(p, s, e, f) for (p, s, e, _), f in zip(notes, fing)]


def pieces():
    P = {
        "c-major-scale-right": _scale_one(C_MAJ, [0, 1, 2, 0, 1, 2, 3, 4], [3, 2, 1, 0, 2, 1, 0]),
        "d-major-scale-right": _scale_one(D_MAJ, [0, 1, 2, 0, 1, 2, 3, 4], [3, 2, 1, 0, 2, 1, 0]),
        "c-major-scale-both": _scale_two(C_MAJ, [0, 1, 2, 0, 1, 2, 3, 4], [9, 8, 7, 6, 5, 7, 6, 5], [3, 2, 1, 0, 2, 1, 0], [6, 7, 5, 6, 7, 8, 9]),
        "d-major-scale-both": _scale_two(D_MAJ, [0, 1, 2, 0, 1, 2, 3, 4], [9, 8, 7, 6, 5, 7, 6, 5], [3, 2, 1, 0, 2, 1, 0], [6, 7, 5, 6, 7, 8, 9]),
        "twinkle-right": [(60, 0, .5, 0), (60, .5, 1, 0), (67, 1, 1.5, 2), (67, 1.5, 2, 2), (69, 2, 2.5, 3), (69, 2.5, 3, 3), (67, 3, 4, 2),
                          (65, 4, 4.5, 3), (65, 4.5, 5, 3), (64, 5, 5.5, 2), (64, 5.5, 6, 2), (62, 6, 6.5, 1), (62, 6.5, 7, 1), (60, 7, 8, 0)],
        "chord-progression": [(48, 0, 1, 5), (60, 0, 1, 0), (64, 0, 1, 2), (67, 0, 1, 4), (41, 1, 2, 8), (65, 1, 2, 0), (69, 1, 2, 2), (72, 1, 2, 4),
                              (43, 2, 3, 7), (67, 2, 3, 0), (71, 2, 3, 2), (74, 2, 3, 4), (48, 3, 4, 5), (60, 3, 4, 0), (64, 3, 4, 2), (67, 3, 4, 4)],
    }
    try:
        P["twinkle-rousseau"] = _with_fingering(read_midi(os.path.join(RP, "twinkle-twinkle-trimmed.mid")), TWINKLE_FING)
        P["nocturne-rousseau"] = _with_fingering(read_midi(os.path.join(RP, "nocturne-trimmed.mid")), _nocturne_fingering())
    except Exception as e: print("rousseau pieces unavailable:", e)
    clips = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/expert_clips.json")
    if os.path.exists(clips):                     # FürElise clips for the expert waves (src/expert_clips.py), CC BY-NC
        for k, c in json.load(open(clips)).items(): P[k] = [tuple(n) for n in c["notes"]]
    return P


# ---------------- training music ----------------
WHITE_MIDI = [m for m in range(LOWEST_MIDI, LOWEST_MIDI + NUM_KEYS) if not is_black(m)]


def random_exercise(rng, seconds=8.0, level=0, hands="both"):
    """Two-hand five-finger exercises. Each hand holds a five-finger position on consecutive white keys (thumb inboard) and plays
    a random walk over its fingers; `level` 0..4 raises tempo and adds black keys, chords, position shifts and wider leaps.
    Returns notes [(pitch, start, end, finger)]."""
    L = min(level, 4)
    beat = [0.6, 0.5, 0.4, 0.33, 0.28][L] * rng.uniform(0.85, 1.2)     # seconds per eighth-note slot
    p_black, p_chord, p_shift, p_rest = [0, .1, .15, .2, .25][L], [0, .05, .12, .18, .25][L], [0, .06, .1, .14, .18][L], 0.12
    notes = []
    for side in ("r", "l"):
        if hands != "both" and hands != side: continue
        if hands == "both" and rng.random() < 0.15: continue          # sometimes one hand rests the whole time
        # thumb's white key: right hand around C4..C6, left around C2..C4 (around the wrists' homes, E5 / E3)
        wi = WHITE_MIDI.index(72 if side == "r" else 48) + int(rng.integers(-5, 6))
        t = 0.0; f = int(rng.integers(0, 5))
        while t < seconds - 0.3:
            nd = int(rng.choice([1, 1, 2, 2, 3, 4])); dur = nd * beat
            if rng.random() < p_rest: t += dur; continue
            if rng.random() < p_shift: wi += int(rng.integers(-4, 5))
            wi = int(np.clip(wi, 7, len(WHITE_MIDI) - 12))
            fs = [f] + ([int(x) for x in rng.choice([g for g in range(5) if g != f], int(rng.integers(1, 3)), replace=False)] if rng.random() < p_chord else [])
            for g in fs:
                # right hand: thumb on the lowest key of the position; left hand mirrored (thumb on the highest)
                idx = wi + g if side == "r" else wi + 4 - g
                p = WHITE_MIDI[idx]
                if rng.random() < p_black and g in (1, 2, 3) and is_black(p + 1): p += 1
                notes.append((p, t, t + dur - 0.06, g if side == "r" else g + 5))     # 60 ms gap so repeated keys are released
            t += dur
            step = int(rng.choice([-2, -1, -1, 0, 1, 1, 2] + ([-3, 3, -4, 4] if L >= 3 else [])))
            f = int(np.clip(f + step, 0, 4))
    return sorted(notes, key=lambda n: (n[1], n[0]))


TRAIN_SCALE_KEYS = {"G": 7, "A": 9, "E": 4}     # C and D major are RoboPianist's eval scales: held out, like typing's test passages


def scale_exercise(rng, seconds=8.0, hands="both"):
    """major scales (up and down, one octave) in G, A or E major with the standard fingering (right 123-1234 / 4321-321, left
    54321-321 / 123-12345, the same patterns RoboPianist's C/D major eval scales use): practice for thumb-under crossings"""
    off = int(rng.choice(list(TRAIN_SCALE_KEYS.values()))); dur = 0.5 * rng.uniform(0.8, 1.2)
    sc = [0, 2, 4, 5, 7, 9, 11, 12]
    rf, rb = [0, 1, 2, 0, 1, 2, 3, 4], [3, 2, 1, 0, 2, 1, 0]
    lf, lb = [9, 8, 7, 6, 5, 7, 6, 5], [6, 7, 5, 6, 7, 8, 9]
    both = hands == "both" and rng.random() < 0.6; right = both or rng.random() < 0.6
    ro = 12 * int(rng.integers(5, 7)) + off; lo = 12 * int(rng.integers(3, 5)) + off
    while ro > 84: ro -= 12
    while lo > 60: lo -= 12
    notes, t = [], 0.0
    while t < seconds - 15 * dur + 1e-6 or not notes:
        for i in range(15):
            j = i if i < 8 else 14 - i
            for side in (("r", "l") if both else (("r",) if right else ("l",))):
                base, f = (ro, (rf[i] if i < 8 else rb[i - 8])) if side == "r" else (lo, (lf[i] if i < 8 else lb[i - 8]))
                notes.append((base + sc[j], t + i * dur, t + (i + 1) * dur - 0.06, f))
        t += 15 * dur + dur
    return sorted(notes, key=lambda n: (n[1], n[0]))


_CORPUS = None
CORPUS_WEIGHTS = dict(chorales=0.35, piano=0.25, folk=0.25, quartets=0.15)
TEMPO_BY_LEVEL = [2.0, 1.7, 1.4, 1.2, 1.0]        # corpus tempo factor: level 0 plays twice as slow as the piece's own tempo


def corpus(test=False):
    """pieces from data/piano_corpus.json (built by piano_corpus.py): the training split, or the held-out split"""
    global _CORPUS
    if _CORPUS is None:
        import json
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "piano_corpus.json")
        _CORPUS = json.load(open(p)) if os.path.exists(p) else []
    return [c for c in _CORPUS if c["test"] == test]


def corpus_excerpt(rng, seconds=8.0, level=0, test=False, piece=None):
    """a random `seconds` window of a corpus piece, starting on a note, time-shifted to 0; notes cut at the window's end"""
    C = corpus(test)
    if not C: return None
    if piece is None:
        kinds = [k for k in CORPUS_WEIGHTS if any(c["kind"] == k for c in C)]
        w = np.array([CORPUS_WEIGHTS[k] for k in kinds]); kind = kinds[rng.choice(len(kinds), p=w / w.sum())]
        cs = [c for c in C if c["kind"] == kind]; piece = cs[rng.integers(len(cs))]
    spq = piece["sec_per_q"] * TEMPO_BY_LEVEL[min(level, 4)] * rng.uniform(0.9, 1.1)
    ns = [(p, s * spq, e * spq, f) for p, s, e, f in piece["notes"]]
    starts = sorted({n[1] for n in ns}); end = ns and max(n[2] for n in ns)
    ok = [t for t in starts if t <= end - seconds] or starts[:1]
    t0 = ok[rng.integers(len(ok))]
    out = [(p, s - t0, min(e, t0 + seconds) - t0 - 0.03, f) for p, s, e, f in ns if t0 <= s < t0 + seconds - 0.1]
    return [n for n in out if n[2] > n[1] + 0.03]


def corpus_tests(n=4, seconds=12.0, level=2):
    """fixed held-out excerpts for scoring (one per kind, same every time)"""
    rng = np.random.default_rng(1234); out = {}
    for kind in CORPUS_WEIGHTS:
        cs = [c for c in corpus(True) if c["kind"] == kind]
        if cs: out[f"heldout-{kind}"] = corpus_excerpt(rng, seconds, level, True, cs[rng.integers(len(cs))])
    return dict(list(out.items())[:n])


def roll(notes, dt, n_steps=None, lead=0.0):
    """-> goal [T, 88] bool (key should be down), finger_key [T, 10] (key index each finger should hold, -1 none), song length s"""
    end = max([n[2] for n in notes], default=0.0) + lead
    T = int(np.ceil(end / dt)) + 1 if n_steps is None else n_steps
    G = np.zeros((T, NUM_KEYS), bool); F = np.full((T, 10), -1, np.int16)
    for p, s, e, f in notes:
        k = p - LOWEST_MIDI
        if not 0 <= k < NUM_KEYS: continue
        a, b = int(round((s + lead) / dt)), max(int(round((s + lead) / dt)) + 1, int(round((e + lead) / dt)))
        G[a:b, k] = True
        if 0 <= f < 10: F[a:b, f] = k
    return G, F, end


if __name__ == "__main__":
    P = pieces()
    for k, v in P.items():
        ps = [n[0] for n in v]; print(f"{k:22s} {len(v):3d} notes  {max(n[2] for n in v):5.1f} s  pitch {min(ps)}-{max(ps)}  fingers {sorted(set(n[3] for n in v))}")
    rng = np.random.default_rng(0)
    for L in range(5):
        n = random_exercise(rng, level=L); print("level", L, len(n), "notes", "black", sum(KEY_BLACK[p - 21] for p, *_ in n))
