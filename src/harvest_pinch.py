"""Reverse-curriculum start states: run a policy, keep states where both chopsticks pinch the object from opposite sides."""
import os, sys, pickle, numpy as np, torch, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
CK = sys.argv[1]; OUT = sys.argv[2]; PER = int(sys.argv[3])


def job(seed):
    torch.set_num_threads(1)
    import env as E
    from ppo import ActorCritic
    ck = torch.load(CK, weights_only=False, map_location="cpu"); ac = ActorCritic(ck["obs_dim"], ck["act_dim"]); ac.load_state_dict(ck["model"])
    e = E.ChopstickEnv(seed=seed); rng = np.random.default_rng(seed); out = []
    while len(out) < PER:
        o = e.reset(); done = False; got = 0
        while not done:
            with torch.no_grad(): a = ac.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].numpy()
            o, r, done, info = e.step(np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1))
            if not done and e.antipodal(e.contact_forces())[0] and e.stick_offsets().max() < 0.022 and rng.uniform() < 0.2 and got < 4:
                out.append(e.snapshot()); got += 1
    return out


if __name__ == "__main__":
    with mp.get_context("fork").Pool(13) as p: res = p.map(job, range(500, 513))
    pool = [s for r in res for s in r]
    from collections import Counter
    print("harvested", len(pool), Counter(s["obj"]["t"] for s in pool))
    pickle.dump(pool, open(OUT, "wb"))
