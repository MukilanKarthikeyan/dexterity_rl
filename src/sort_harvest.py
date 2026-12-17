"""Harvest mid-carry start states for SortEnv (v3 reverse curriculum).

A trained sort policy (default: sort_v1 last, which lifts objects clear of the rim ~85% of the time) controls the fingers and
wrist rotation; once the object is cleared, a scripted wrist translation carries it toward its bowl at ~3 cm above the rim.
States where the object is held airborne and pinched are snapshotted along the way, so the pool covers the whole carry,
from just-lifted to directly over the bowl.

usage: python src/sort_harvest.py [--ckpt runs/sort_v1/teacher_last.pt] [--episodes 300] [--out data/sort_carry_states.pkl]
"""
import os, sys, argparse, pickle, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import scene, sort_env as SE
from ppo import ActorCritic

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="runs/sort_v1/teacher_last.pt"); ap.add_argument("--episodes", type=int, default=300)
ap.add_argument("--out", default="data/sort_carry_states.pkl"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
e = SE.SortEnv(seed=a.seed, level=0)
pool, stats = [], dict(cleared=0, reached=0, dropped=0)
for ep in range(a.episodes):
    o = e.reset(); done = False; scripted = False; k = 0
    while not done:
        with torch.no_grad(): act = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
        act = act + 0.1 * e.rng.standard_normal(act.shape)              # a little diversity
        op = e.d.xpos[e.objs[e.obj][0]]; tb = e.bowl_xy(e.target_bowl)
        if e.cleared: scripted = True
        if scripted:
            goal = np.r_[tb, scene.TABLE_Z + SE.WALL_H + e.obj_rest_h + 0.03]
            err = goal - op; err[:2] *= 1.0 if np.linalg.norm(err[:2]) > 0.002 else 0.0
            act[:3] = np.clip(err / 0.008 * 0.5, -0.5, 0.5)
        o, r, done, info = e.step(np.clip(act, -1, 1))
        if not scripted: continue
        f = e.contact_forces(); pinched, _ = e.antipodal(f)
        dxy = np.linalg.norm(e.d.xpos[e.objs[e.obj][0]][:2] - tb)
        if pinched and f[3] < 1e-6 and not done:
            k += 1
            if k % 4 == 1: s = e.snapshot_sort(); s["dxy"] = float(dxy); pool.append(s)
        if dxy < 0.008 and pinched: stats["reached"] += 1; break
    stats["cleared"] += int(scripted); stats["dropped"] += int(bool(info.get("drop_obj"))) if done else 0
    if ep % 25 == 0: print(ep, len(pool), stats, flush=True)
d = np.array([s["dxy"] for s in pool])
print("states", len(pool), "dxy cm quantiles", np.round(100 * np.quantile(d, [0, 0.25, 0.5, 0.75, 1]), 1), stats)
pickle.dump(pool, open(os.path.join(scene.ROOT, a.out), "wb"))
