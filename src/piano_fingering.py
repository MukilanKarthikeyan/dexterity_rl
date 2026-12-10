"""Automatic piano fingering for the Wuji hands (printed music and MIDI rarely carry fingering).

Per hand, notes are grouped by onset (a group = a single note or a chord). Each group gets a finger per note, in pitch order
(right hand: thumb lowest; left hand: thumb highest). Viterbi over the groups minimises:
  - hand movement: the hand position implied by each finger on its key (finger f sits f white keys from the thumb), so a
    thumb-under in a scale is cheaper than running out of fingers and jumping;
  - movement under time pressure (a big shift in little time costs more);
  - stretch inside a chord, with a hard limit on the Wuji hand's span (fingertips ~24 mm apart, about one white key);
  - thumb or little finger on a black key; reusing the same finger for a different key right away;
  - fingers still holding an earlier note cannot be used.
The model is our own, in the spirit of rule-based fingering models (cost per transition, dynamic programming).
"""
import itertools, numpy as np
import piano_scene as PS

KEYW = 0.0235                  # white key pitch (m): the Wuji fingertip spacing is about the same
MAX_SPREAD = 2.0               # max spread of implied hand positions inside one group, in white keys (span limit)


def kx(p): return PS.KEY_X[p - PS.LOWEST_MIDI] / KEYW            # key position in white-key units


def black(p): return bool(PS.KEY_BLACK[p - PS.LOWEST_MIDI])


def groups(notes, eps=0.02):
    """notes [(pitch, start, end)] -> list of (start, [indices sorted by pitch])"""
    order = sorted(range(len(notes)), key=lambda i: (notes[i][1], notes[i][0])); G = []
    for i in order:
        if G and abs(notes[i][1] - G[-1][0]) <= eps: G[-1][1].append(i)
        else: G.append((notes[i][1], [i]))
    return [(t, sorted(ix, key=lambda i: notes[i][0])) for t, ix in G]


def finger_hand(notes, side):
    """notes [(pitch, start, end)] of one hand -> list of local fingers 0..4 (0 = thumb), same order as notes. Notes that cannot
    be fingered (more than 5 at once, beyond the span) get -1."""
    if not notes: return []
    G = groups(notes); sgn = 1 if side == "r" else -1
    out = [-1] * len(notes)
    # candidate fingerings per group: increasing fingers for ascending pitch (right hand) / decreasing (left hand)
    cands = []
    for t, ix in G:
        n = len(ix); cs = []
        if n <= 5:
            for fs in itertools.combinations(range(5), n):
                fs = fs if side == "r" else fs[::-1]
                h = np.array([kx(notes[i][0]) - sgn * f for i, f in zip(ix, fs)])       # implied thumb position
                spread = h.max() - h.min()
                if spread > MAX_SPREAD: continue
                c = 0.4 * spread ** 2
                for i, f in zip(ix, fs):
                    if black(notes[i][0]): c += 1.0 if f == 0 else (0.4 if f == 4 else 0.0)
                    c += 0.08 * (f == 4) + 0.04 * (f == 3)
                cs.append((fs, float(h.mean()), c))
        if not cs:                                   # keep the outer note (melody on top in the right hand, bass in the left)
            keep = ix[-1] if side == "r" else ix[0]
            cs = [((f,), kx(notes[keep][0]) - sgn * f, 0.0) for f in range(5)]; ix[:] = [keep]
        cands.append(cs)
    # Viterbi
    cost = [np.array([c for _, _, c in cands[0]])]; back = []
    for g in range(1, len(G)):
        t0, ix0 = G[g - 1]; t1, ix1 = G[g]; dt = max(t1 - t0, 0.03)
        held = [notes[i] for i in ix0 if notes[i][2] > t1 + 0.02]                    # still sounding at the new onset
        prev, cur = cands[g - 1], cands[g]; M = np.full((len(prev), len(cur)), np.inf)
        for a, (fa, ha, _) in enumerate(prev):
            busy = {f for i, f in zip(ix0, fa) if notes[i][2] > t1 + 0.02}
            for b, (fb, hb, cb) in enumerate(cur):
                if busy & set(fb): continue
                mv = abs(hb - ha)
                c = cb + 0.6 * mv + (0.8 if mv > 0.5 else 0.0) + 0.08 * mv / dt
                if held and mv > 1.0: c += 2.0 * (mv - 1.0)                           # holding a key anchors the hand
                for i, f in zip(ix1, fb):                                            # same finger, different key, no time
                    for j, f0 in zip(ix0, fa):
                        if f == f0 and notes[i][0] != notes[j][0]: c += 1.5 if dt < 0.4 else 0.5
                M[a, b] = c
        tot = cost[-1][:, None] + M; back.append(np.argmin(tot, 0)); cost.append(tot.min(0))
    k = int(np.argmin(cost[-1])); path = [k]
    for b in reversed(back): k = int(b[k]); path.append(k)
    path = path[::-1]
    for (t, ix), cs, k in zip(G, cands, path):
        for i, f in zip(ix, cs[k][0]): out[i] = int(f)
    return out


def finger_piece(notes_r, notes_l):
    """two hands' notes [(pitch, start, end)] -> notes [(pitch, start, end, finger)], fingers 0-4 right, 5-9 left"""
    out = []
    for side, ns, base in (("r", notes_r, 0), ("l", notes_l, 5)):
        fs = finger_hand(ns, side)
        out += [(p, s, e, base + f) for (p, s, e), f in zip(ns, fs) if f >= 0]
    return sorted(out, key=lambda n: (n[1], n[0]))


if __name__ == "__main__":
    import piano_music as PM
    P = PM.pieces(); tot = agree = 0
    for nm, notes in P.items():
        r = [(p, s, e) for p, s, e, f in notes if f < 5]; l = [(p, s, e) for p, s, e, f in notes if f >= 5]
        ref = {(p, round(s, 3)): f for p, s, e, f in notes}
        got = finger_piece(r, l); a = sum(ref.get((p, round(s, 3))) == f for p, s, e, f in got)
        print(f"{nm:22s} agreement with RoboPianist's fingering {a}/{len(notes)} = {a / len(notes):.2f}")
        tot += len(notes); agree += a
    print(f"overall {agree / tot:.2f}")
