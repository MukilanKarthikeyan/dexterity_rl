"""PPO for two-hand piano (RoboPianist piano). Same PPO as typing; curriculum on exercise level (tempo, black keys, chords, shifts)."""
import os, sys, time, csv, argparse, numpy as np, torch, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from ppo import ActorCritic


def worker(remote, seeds, reward_v, weighted=False, obs_v="grid"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import piano_env as PE
    envs = [PE.PianoEnv(seed=s, reward_v=reward_v, weighted=weighted, obs_v=obs_v) for s in seeds]
    remote.send((np.stack([e.obs() for e in envs]), envs[0].obs_dim, envs[0].act_dim))
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            oo, rr, dd, tt, infos = [], [], [], [], []
            for e, a in zip(envs, data):
                o, r, d, info = e.step(a); term = o
                if d: infos.append(info); o = e.reset()
                oo.append(o); rr.append(r); dd.append(d); tt.append(0.0)
            remote.send((np.stack(oo), np.array(rr), np.array(dd), np.array(tt), infos))
        elif cmd == "set":
            for e in envs:
                for k, v in data.items(): setattr(e, k, v)
            remote.send(None)
        elif cmd == "close": break


class Vec:
    def __init__(self, nw, per, seed, reward_v, weighted=False, obs_v="grid"):
        ctx = mp.get_context("fork"); self.remotes = []
        for w in range(nw):
            a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, [seed * 1000 + w * per + i for i in range(per)], reward_v, weighted, obs_v), daemon=True).start(); self.remotes.append(a)
        res = [r.recv() for r in self.remotes]; self.obs = np.concatenate([x[0] for x in res]); self.obs_dim, self.act_dim = res[0][1], res[0][2]; self.n = len(self.obs); self.per = per
    def step(self, acts):
        for i, r in enumerate(self.remotes): r.send(("step", acts[i * self.per:(i + 1) * self.per]))
        res = [r.recv() for r in self.remotes]
        return (np.concatenate([x[0] for x in res]), np.concatenate([x[1] for x in res]), np.concatenate([x[2] for x in res]),
                np.concatenate([x[3] for x in res]), [i for x in res for i in x[4]])
    def set_attr(self, **kw):
        for r in self.remotes: r.send(("set", kw))
        for r in self.remotes: r.recv()
    def close(self):
        for r in self.remotes: r.send(("close", None))


def train(a):
    dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
    venv = Vec(a.workers, a.per_worker, a.seed, a.reward_v, a.weighted, a.obs_v)
    ac = ActorCritic(venv.obs_dim, venv.act_dim).to(dev)
    if a.init: ac.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr); lr = a.lr; N, T = venv.n, a.horizon
    lvl = a.level; venv.set_attr(level=lvl, seconds=a.seconds)
    if a.p_corpus: venv.set_attr(p_corpus=a.p_corpus, p_scale=a.p_scale)       # real-music excerpts in practice
    if a.piece:                                                     # one piece only (RoboPianist-style), no curriculum
        import piano_music as PM
        venv.set_attr(piece=PM.pieces()[a.piece]); a.max_level = lvl
    obs = torch.tensor(venv.obs, dtype=torch.float32, device=dev); hist = []; t0 = time.time(); total = 0; W = None
    logf = open(os.path.join(a.out, "train_log.csv"), "w", newline="")
    for it in range(10 ** 9):
        ob = torch.zeros(T, N, venv.obs_dim, device=dev); ac_ = torch.zeros(T, N, venv.act_dim, device=dev)
        lp = torch.zeros(T, N, device=dev); vals = torch.zeros(T + 1, N, device=dev); rew = torch.zeros(T, N, device=dev); dn = torch.zeros(T, N, device=dev)
        for t in range(T):
            with torch.no_grad():
                ac.norm.update(obs); dist, v = ac.dist(obs); act = dist.sample()
            o2, r, d, _, infos = venv.step(act.clamp(-1, 1).cpu().numpy())
            ob[t], ac_[t], lp[t], vals[t] = obs, act, dist.log_prob(act).sum(-1), v
            rew[t] = torch.tensor(r, device=dev, dtype=torch.float32); dn[t] = torch.tensor(d, device=dev, dtype=torch.float32)
            hist += infos; obs = torch.tensor(o2, dtype=torch.float32, device=dev)
        with torch.no_grad(): vals[T] = ac.dist(obs)[1]
        adv = torch.zeros(T, N, device=dev); g = 0
        for t in reversed(range(T)):
            delta = rew[t] + a.gamma * vals[t + 1] * (1 - dn[t]) - vals[t]; g = delta + a.gamma * a.lam * (1 - dn[t]) * g; adv[t] = g
        ret = adv + vals[:T]
        B = T * N; fo, fa, flp, fadv, fret = ob.reshape(B, -1), ac_.reshape(B, -1), lp.reshape(B), adv.reshape(B), ret.reshape(B)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8); st = []
        for ep in range(a.epochs):
            perm = torch.randperm(B, device=dev)
            for mb in perm.chunk(a.minibatches):
                dist, v = ac.dist(fo[mb]); nlp = dist.log_prob(fa[mb]).sum(-1); ratio = (nlp - flp[mb]).exp()
                pl = -torch.min(ratio * fadv[mb], ratio.clamp(1 - a.clip, 1 + a.clip) * fadv[mb]).mean()
                vl = ((v - fret[mb]) ** 2).mean(); ent = dist.entropy().sum(-1).mean()
                opt.zero_grad(); (pl + a.vcoef * vl).backward(); torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0); opt.step()
                with torch.no_grad(): kl = (flp[mb] - nlp).mean().item()
                st.append((pl.item(), vl.item(), ent.item(), kl))
            if kl > 2 * a.kl: lr = max(1e-5, lr / 1.5)
            elif kl < a.kl / 2: lr = min(1e-3, lr * 1.5)
            for gp in opt.param_groups: gp["lr"] = lr
        total += B; st = np.mean(st, 0); rec = hist[-800:]
        row = dict(iter=it, steps=total, time_min=(time.time() - t0) / 60, fps=total / (time.time() - t0), episodes=len(rec),
                   ret=np.mean([e["ret"] for e in rec]) if rec else 0, policy_loss=st[0], value_loss=st[1], entropy=st[2], kl=st[3], lr=lr, std=ac.log_std.exp().mean().item())
        cur = [e for e in rec if e["level"] == lvl]
        for k in ("f1", "precision", "recall", "energy", "notes") + (("sf1", "sprecision", "srecall") if a.weighted else ()) + (("right_finger", "fingers_used", "posture") if a.reward_v in ("p4", "p4s") else ()):
            row[k] = np.mean([e[k] for e in cur]) if cur else np.nan
        row["level"] = lvl; row["n_cur"] = len(cur)
        if len(cur) >= 300 and lvl < a.max_level and row["sf1" if a.weighted else "f1"] > a.adv_at:     # weighted: the notes must sound
            lvl += 1; venv.set_attr(level=lvl); hist = []                         # harder exercises
        row["unstable"] = np.mean([e["unstable"] for e in rec]) if rec else 0
        if W is None: W = csv.DictWriter(logf, fieldnames=list(row)); W.writeheader()
        W.writerow(row); logf.flush(); hist = hist[-2000:]
        if it % 10 == 0: print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k not in ("policy_loss", "entropy", "lr")), flush=True)
        ck = dict(model=ac.state_dict(), obs_dim=venv.obs_dim, act_dim=venv.act_dim, iter=it, steps=total, level=lvl, reward_v=a.reward_v, weighted=a.weighted, piece=a.piece, obs_v=a.obs_v, task="piano")
        if it % 100 == 0: torch.save(ck, os.path.join(a.out, f"piano_{it:05d}.pt"))
        torch.save(ck, os.path.join(a.out, "piano_last.pt"))
        if a.max_minutes and row["time_min"] > a.max_minutes: break
        if a.max_steps and total >= a.max_steps: break
    venv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/piano_v1"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--per_worker", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=64); ap.add_argument("--max_minutes", type=float, default=0); ap.add_argument("--max_steps", type=float, default=0); ap.add_argument("--reward_v", default="p1")
    ap.add_argument("--weighted", action="store_true", help="hammer action: loudness from strike speed, too-slow presses are silent")
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2); ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--vcoef", type=float, default=1.0); ap.add_argument("--kl", type=float, default=0.01); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None); ap.add_argument("--obs_v", default="grid"); ap.add_argument("--level", type=int, default=0); ap.add_argument("--max_level", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=8.0); ap.add_argument("--piece", default=None); ap.add_argument("--p_corpus", type=float, default=0.0); ap.add_argument("--p_scale", type=float, default=0.3); ap.add_argument("--adv_at", type=float, default=0.7)
    train(ap.parse_args())
