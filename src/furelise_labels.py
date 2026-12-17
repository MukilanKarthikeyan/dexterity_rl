"""Per-note finger labels (and wrist paths) from the FürElise dataset's human hand motion.

FürElise (Wang et al., SIGGRAPH Asia 2024; huggingface.co/datasets/rcwang/for_elise, CC BY-NC 4.0, so research only) has
3D hand motion of 15 pianists playing 153 pieces (MANO hands, 21 joints per hand at 59.94 fps), the key presses per frame and
the MIDI. It has no fingering labels. This script derives them: at each key's onset, the finger is the fingertip closest to
that key, with a bonus for the tip that moved down as the key went down (2026-12-15: ring and middle tips are only
19-20 mm apart in the reconstruction, so distance alone is ambiguous there). Every label carries its distance, its margin
over the runner-up and how far its tip dropped, so noisy labels can be filtered.
(The motion agrees with the MIDI at F1 0.86, per the paper, so some labels will be wrong.)

Geometry: FürElise's 88 key meshes (visualizer/assets/piano_meshes/<i>.obj) are in the motion's frame once rotated as their
visualizer does (+90 deg about x). The joint order (OpenPose-style or MANO-with-tips) and the key-mesh mapping are not
documented, so both are chosen from the data: the combination with the smallest median onset distance wins, and it's
reported. Thumb..pinky order is checked against the hand's own geometry.

Safety: the dataset's .pkl files are pickles from the internet; they're loaded with a restricted unpickler that only builds
numpy arrays and plain containers, so a pickle can't run code here.

Output data/furelise_notes.json:
  pieces: [{piece_id, name, composer, subject_id, fps, mapping,
            notes: [[pitch, start_s, end_s, finger 0-9 (0-4 right thumb..pinky, 5-9 left), dist_mm, margin_mm, wuji_ok, drop_mm]],
            wrist: {"r": [[t, x, y, z]...], "l": ...} at 20 Hz, metres, keyboard frame (x along the keyboard, low to high)}]
  summary: counts, kept share by confidence, agreement with our Viterbi annotator (src/piano_fingering.py)
Run:  python -I src/furelise_labels.py [--root third_party_dl/for_elise] [--pieces 0,1,2] [--max_pieces N]
"""
import os, sys, io, json, glob, zipfile, pickle, argparse, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
LOWEST = 21                                  # key index 0 = MIDI 21 (A0)
TIPS = {"openpose": [4, 8, 12, 16, 20], "mano_tips": [16, 17, 18, 19, 20]}       # thumb, index, middle, ring, pinky
CONF_DIST, CONF_MARGIN = 0.020, 0.008        # a label is "confident" if its tip is within 20 mm and 8 mm closer than any other


# ---------------------------------------------------------------- safe loading
class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
               ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
               ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"), ("builtins", "frozenset"),
               ("collections", "OrderedDict"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED: return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} (not a numpy array or plain container)")


def load_pkl(f): return SafeUnpickler(f).load()


class Source:
    """reads pieces from the unzipped folder or straight from dataset.zip (no need to unzip 47 GB)"""
    def __init__(self, root):
        self.dir = next((d for d in (os.path.join(root, "dataset"), root) if glob.glob(os.path.join(d, "*", "motion.pkl"))), None)
        z = os.path.join(root, "dataset.zip"); self.zip = None
        if self.dir is None:
            self.zip = zipfile.ZipFile(z); self.names = {n for n in self.zip.namelist()}
            self.base = {os.path.basename(os.path.dirname(n)): os.path.dirname(n) for n in self.names if n.endswith("/motion.pkl")}
        else:
            self.base = {os.path.basename(os.path.dirname(p)): os.path.dirname(p) for p in glob.glob(os.path.join(self.dir, "*", "motion.pkl"))}

    def ids(self): return sorted(self.base, key=lambda s: int(s) if s.isdigit() else s)

    def open(self, pid, rel):
        p = self.base[pid] + "/" + rel
        return io.BytesIO(self.zip.read(p)) if self.zip else open(p, "rb")


# ---------------------------------------------------------------- piano geometry
def key_segments(root):
    """-> per key (88): the top surface's centre line as a segment (a, b) in mesh coordinates, and is-black"""
    segs, black = [], []
    for i in range(88):
        V = np.array([[float(x) for x in l.split()[1:4]] for l in open(os.path.join(root, "visualizer/assets/piano_meshes", f"{i}.obj"))
                      if l.startswith("v ")])
        lo, hi = V.min(0), V.max(0); top = hi[1]; zc = (lo[2] + hi[2]) / 2
        segs.append(((lo[0], top, zc), (hi[0], top, zc))); black.append(((i + 9) % 12) in (1, 3, 6, 8, 10))
    return np.array(segs), np.array(black)


MAPPINGS = {    # mesh (x, y, z) -> motion frame, candidates; the data picks one
    "rotx+90": lambda P: np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1),
    "rotx-90": lambda P: np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1),
    "identity": lambda P: P,
}


def seg_dist(X, a, b):
    """distance from points X [..., 3] to segment a-b"""
    ab = b - a; t = np.clip(((X - a) * ab).sum(-1) / (ab @ ab), 0, 1)
    return np.linalg.norm(X - (a + t[..., None] * ab), axis=-1)


# ---------------------------------------------------------------- per piece
def onsets(pk):
    """pressed keys [T, 88] -> [(key, start_frame, end_frame)]"""
    on = np.asarray(pk) > 0; out = []
    for k in range(on.shape[1]):
        d = np.diff(np.r_[0, on[:, k].astype(np.int8), 0]); s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        out += [(k, a, b) for a, b in zip(s, e)]
    return sorted(out, key=lambda n: (n[1], n[0]))


def tips(motion, order):
    """-> [T, 10, 3]: right thumb..pinky, then left thumb..pinky"""
    return np.concatenate([np.asarray(motion[h]["joints"])[:, TIPS[order]] for h in ("right", "left")], 1)


DESCENT_W = 1.0       # cost = distance - DESCENT_W * how far the tip moved down around the onset (both in metres)


def label(motion, pk, segs, mapping, order, fps, descent=True):
    """per key onset: the finger whose tip is nearest the key, minus a bonus for moving down as the key goes down (the
    pressing finger drops ~12 mm around the onset, its neighbours ~4 mm). dist is the chosen tip's distance; margin is the
    runner-up's cost minus the winner's."""
    S = MAPPINGS[mapping](segs); X = tips(motion, order); T = min(len(X), len(pk)); out = []
    up = 2 if mapping == "rotx+90" else 1                              # vertical axis in the motion frame
    for k, s, e in onsets(pk[:T]):
        f = min(s + 2, e - 1, T - 1)                                   # two frames in: the key is going down
        d = seg_dist(X[f], S[k, 0], S[k, 1])                           # [10]
        drop = X[max(0, s - 5), :, up] - X[min(T - 1, s + 1), :, up] if descent else np.zeros(10)
        c = d - DESCENT_W * drop; o = np.argsort(c)
        out.append((k + LOWEST, s / fps, e / fps, int(o[0]), float(d[o[0]]), float(c[o[1]] - c[o[0]]), float(drop[o[0]])))
    return out


def wuji_ok(notes):
    """per note: False if its hand's chord (same onset +-20 ms) needs more span than the Wuji hand has (piano_fingering's model)"""
    import piano_fingering as PF
    ok = [True] * len(notes); by = collections.defaultdict(list)
    for i, n in enumerate(notes): by[(n[3] >= 5, round(n[1] / 0.02))].append(i)
    for (left, _), ix in by.items():
        if len(ix) < 2: continue
        sgn = -1 if left else 1
        pos = [PF.kx(notes[i][0]) - sgn * (notes[i][3] % 5) for i in ix if 21 <= notes[i][0] <= 108]
        if pos and max(pos) - min(pos) > PF.MAX_SPREAD:
            for i in ix: ok[i] = False
    return ok


def wrist_path(motion, mapping_inv_axis, fps, hz=20):
    out = {}
    for h, s in (("right", "r"), ("left", "l")):
        J = np.asarray(motion[h]["joints"])[:, 0]; idx = np.arange(0, len(J), max(1, int(round(fps / hz))))
        out[s] = [[round(i / fps, 3)] + [round(float(v), 4) for v in J[i]] for i in idx]
    return out


def viterbi_agreement(notes):
    """share of confident labels where our Viterbi annotator (given the human's hand split) picks the same finger"""
    import piano_fingering as PF
    agree = tot = 0
    for side, base in (("r", 0), ("l", 5)):
        ns = [n for n in notes if base <= n[3] < base + 5 and 21 <= n[0] <= 108]
        if not ns: continue
        fs = PF.finger_hand([(n[0], n[1], n[2]) for n in ns], side)
        for n, f in zip(ns, fs):
            if n[4] < CONF_DIST and n[5] > CONF_MARGIN: tot += 1; agree += int(f == n[3] - base)
    return agree, tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.join(ROOT, "third_party_dl/for_elise"))
    ap.add_argument("--pieces", default=None); ap.add_argument("--max_pieces", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/furelise_notes.json")); a = ap.parse_args()
    src = Source(a.root); segs, _ = key_segments(a.root)
    meta = {str(m["piece_id"]): m for m in json.load(open(os.path.join(a.root, "metadata.json")))}
    ids = src.ids()
    if a.pieces: ids = [i for i in ids if str(int(i)) in a.pieces.split(",") or i in a.pieces.split(",")]
    if a.max_pieces: ids = ids[:a.max_pieces]
    fps = 59.94

    # choose joint order and key mapping on the first piece: smallest median onset distance
    m0 = load_pkl(src.open(ids[0], "motion.pkl")); pk0 = np.asarray(load_pkl(src.open(ids[0], "vis/pressed_keys.pkl")))
    score = {(mp, od): np.median([n[4] for n in label(m0, pk0, segs, mp, od, fps, descent=False)]) for mp in MAPPINGS for od in TIPS}
    (mapping, order), best = min(score.items(), key=lambda kv: kv[1])
    print("median onset distance (mm) per (mapping, joint order):", {f"{k[0]}/{k[1]}": round(v * 1e3, 1) for k, v in score.items()})
    print(f"using {mapping} / {order}: median {best * 1e3:.1f} mm", flush=True)
    if best > 0.03: print("WARNING: median fingertip-key distance > 30 mm; the geometry is probably wrong, labels unreliable")
    # thumb..pinky check: on the right hand the thumb should sit at lower keys than the pinky (and the reverse on the left)
    Xr = tips(m0, order); ax = MAPPINGS[mapping](segs)[:, 0]; kdir = ax[-1] - ax[0]; kdir /= np.linalg.norm(kdir)
    r_ok = float(np.median((Xr[:, 4] - Xr[:, 0]) @ kdir)) > 0; l_ok = float(np.median((Xr[:, 9] - Xr[:, 5]) @ kdir)) < 0
    print(f"finger order check: right pinky above thumb {r_ok}, left pinky below thumb {l_ok}")

    pieces = []; S = collections.Counter(); ag = tt = 0
    for n_done, pid in enumerate(ids):
        try:
            m = m0 if pid == ids[0] else load_pkl(src.open(pid, "motion.pkl"))
            pk = pk0 if pid == ids[0] else np.asarray(load_pkl(src.open(pid, "vis/pressed_keys.pkl")))
        except Exception as ex: print(f"piece {pid}: skipped ({ex})"); S["skipped"] += 1; continue
        L = label(m, pk, segs, mapping, order, fps); ok = wuji_ok(L)
        notes = [[p, round(s, 4), round(e, 4), f, round(d * 1e3, 1), round(g * 1e3, 1), w, round(dr * 1e3, 1)] for (p, s, e, f, d, g, dr), w in zip(L, ok)]
        conf = [n for n in L if n[4] < CONF_DIST and n[5] > CONF_MARGIN]
        S["notes"] += len(L); S["confident"] += len(conf); S["wuji_infeasible"] += ok.count(False)
        a_, t_ = viterbi_agreement(L); ag += a_; tt += t_
        md = meta.get(str(int(pid)) if pid.isdigit() else pid, {})
        pieces.append(dict(piece_id=pid, name=md.get("name"), composer=md.get("composer"), subject_id=md.get("subject_id"), fps=fps,
                           mapping=f"{mapping}/{order}", notes=notes, wrist=wrist_path(m, None, fps)))
        print(f"[{n_done + 1}/{len(ids)}] {pid} {md.get('composer', '')}: {md.get('name', '')[:50]}  notes {len(L)}, "
              f"confident {len(conf) / max(1, len(L)):.0%}, median dist {np.median([n[4] for n in L]) * 1e3 if L else 0:.1f} mm", flush=True)
    summary = dict(pieces=len(pieces), notes=S["notes"], confident=S["confident"], confident_share=S["confident"] / max(1, S["notes"]),
                   wuji_infeasible_share=S["wuji_infeasible"] / max(1, S["notes"]), skipped=S["skipped"],
                   viterbi_agreement_on_confident=ag / max(1, tt), mapping=f"{mapping}/{order}", median_onset_dist_mm=best * 1e3,
                   finger_order_check=dict(right=r_ok, left=l_ok), confident_rule=f"dist < {CONF_DIST * 1e3:.0f} mm and margin > {CONF_MARGIN * 1e3:.0f} mm",
                   licence="CC BY-NC 4.0 (FürElise): research only; models trained on these labels are non-commercial (data/LICENSES.json: furelise)")
    json.dump(dict(summary=summary, pieces=pieces), open(a.out, "w"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
