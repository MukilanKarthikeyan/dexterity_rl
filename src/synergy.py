"""Fixed-finger ablation: the single open/close synergy for a grip.

The fixed hand drives finger targets  ctrl_hand + a * 1.2 * prior_sd * u,  a in [-1, 1]: a straight line inside the open hand's
own action box (|u| <= 1).  u is chosen per grip, by the same procedure for every grip, so that the tips can close
(gap <= 3 mm) and open wide (up to 30 mm) while both sticks stay put in the hand.  Picking it by hand (e.g. "extend index and
middle") is unfair: that direction spans only 3-8 mm of tip gap on the current grip and 7-16 mm on the textbook grip.

usage: python src/synergy.py --grip current|textbook     -> data/prior/synergy_<grip>.npy
"""
import os, sys, argparse, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
_E = {}


def _env(grip):
    if grip not in _E:
        import env as E
        e = E.ChopstickEnv(seed=0, grip=grip, hand="open"); e.obj_types = ["pill"]; _E[grip] = e
    return _E[grip]


def measure(args):
    grip, u = args
    e = _env(grip); out = {}
    for s in (-1.0, 1.0):
        e.rng = np.random.default_rng(0); e.reset()
        b, qa, da, g = e.objs[e.obj]; e.d.qpos[qa:qa + 3] = [2.0, 2.0, 0.5]; e.m.body_gravcomp[b] = 1.0     # object out of the way
        a = np.zeros(26); a[6:] = s * u
        for t in range(20): e.step(a)
        tu, tl = e.tips(); out[s] = (np.linalg.norm(tu - tl) * 1e3, max(e.stick_offsets()) * 1e3)
    gmin, gmax = min(out[-1][0], out[1][0]), max(out[-1][0], out[1][0]); off = max(out[-1][1], out[1][1])
    score = min(gmax, 30.0) - 2.0 * max(0.0, gmin - 3.0) - 1.5 * max(0.0, off - 4.0)
    return score, gmin, gmax, off


def search(grip, iters=25, pop=48, elite=8, procs=6, seed=0):
    rng = np.random.default_rng(seed); mu = np.zeros(20); sd = np.full(20, 1.0); best = (-1e9, None, None)
    with mp.Pool(procs) as pool:
        for it in range(iters):
            X = mu + sd * rng.standard_normal((pop, 20)); X[0] = mu; U = np.tanh(X)
            R = pool.map(measure, [(grip, u) for u in U]); S = np.array([r[0] for r in R]); idx = np.argsort(-S)[:elite]
            mu = X[idx].mean(0); sd = np.maximum(X[idx].std(0), 0.05)
            if S[idx[0]] > best[0]: best = (S[idx[0]], U[idx[0]].copy(), R[idx[0]])
            _, gmin, gmax, off = best[2]
            print(f"{grip} it {it:2d} score {best[0]:6.2f} tip gap {gmin:5.1f}-{gmax:5.1f} mm  stick offset {off:4.1f} mm", flush=True)
    return best


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(); ap.add_argument("--grip", required=True); ap.add_argument("--iters", type=int, default=25); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    s, u, r = search(a.grip, a.iters, procs=a.procs)
    import scene
    np.save(os.path.join(scene.ROOT, f"data/prior/synergy_{a.grip}.npy"), u)
    print("saved", a.grip, "score", round(s, 2), "gap", np.round(r[1:3], 1), "offset", round(r[3], 1))
