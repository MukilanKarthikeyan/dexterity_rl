"""SAC for the piano (DroQ-style critics: dropout + layer norm, as RoboPianist used), for per-song experts.
Same environments, reward, observation and logging columns as piano_ppo.py, so runs compare directly.

  python src/piano_sac.py --out runs/sac_twinkle --piece twinkle-right --reward_v p4 --obs_v events --max_minutes 300
"""
import os, sys, time, csv, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from ppo import RunningNorm
from piano_ppo import Vec


def mlp(i, o, h, drop=0.0):
    L = []; d = i
    for k in h:
        L += [nn.Linear(d, k)] + ([nn.Dropout(drop), nn.LayerNorm(k)] if drop else []) + [nn.ReLU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__(); self.norm = RunningNorm(obs_dim); self.net = mlp(obs_dim, 2 * act_dim, (512, 256, 128))
    def forward(self, o):
        mu, ls = self.net(self.norm(o)).chunk(2, -1); return mu, ls.clamp(-5, 1)
    def sample(self, o):
        mu, ls = self(o); std = ls.exp(); u = mu + std * torch.randn_like(mu); a = torch.tanh(u)
        lp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, lp, std
    def act_mean(self, o): return torch.tanh(self(o)[0])


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, drop):
        super().__init__(); self.q = nn.ModuleList([mlp(obs_dim + act_dim, 1, (512, 512), drop) for _ in range(2)])
    def forward(self, x, a): z = torch.cat([x, a], -1); return torch.cat([q(z) for q in self.q], -1)


def load_actor(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False); pi = Actor(ck["obs_dim"], ck["act_dim"]).to(dev)
    pi.load_state_dict(ck["model"]); pi.eval(); return pi


def train(a):
    dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
    venv = Vec(a.workers, a.per_worker, a.seed, a.reward_v, False, a.obs_v)
    import piano_music as PM
    venv.set_attr(piece=PM.pieces()[a.piece])
    O, A, N = venv.obs_dim, venv.act_dim, venv.n
    pi = Actor(O, A).to(dev); qf = Critic(O, A, a.drop).to(dev); qt = Critic(O, A, a.drop).to(dev); qt.load_state_dict(qf.state_dict())
    log_alpha = torch.tensor(np.log(a.alpha0), device=dev, requires_grad=True); target_ent = -a.ent_frac * A
    opi = torch.optim.Adam(pi.parameters(), lr=a.lr); oq = torch.optim.Adam(qf.parameters(), lr=a.lr); oa = torch.optim.Adam([log_alpha], lr=a.lr)
    S = a.buffer; Bo = torch.zeros(S, O, device=dev); Ba = torch.zeros(S, A, device=dev); Br = torch.zeros(S, device=dev)
    Bn = torch.zeros(S, O, device=dev); Bd = torch.zeros(S, device=dev); ptr = 0; size = 0
    obs = torch.tensor(venv.obs, dtype=torch.float32, device=dev); hist = []; t0 = time.time(); total = 0; W = None; st = []
    logf = open(os.path.join(a.out, "train_log.csv"), "w", newline=""); it = 0; next_ck = 0
    while True:
        with torch.no_grad():
            pi.norm.update(obs)
            act = torch.rand(N, A, device=dev) * 2 - 1 if total < a.warmup else pi.sample(obs)[0]
        o2, r, d, _, infos = venv.step(act.cpu().numpy())
        o2t = torch.tensor(o2, dtype=torch.float32, device=dev)
        # the worker auto-resets: for a finished env o2 is the next episode's first observation, so the transition is
        # stored as terminal (episodes end on the piece's length, like PPO's done)
        idx = (torch.arange(N, device=dev) + ptr) % S
        Bo[idx], Ba[idx], Br[idx], Bn[idx], Bd[idx] = obs, act, torch.tensor(r, device=dev, dtype=torch.float32), o2t, torch.tensor(d, device=dev, dtype=torch.float32)
        ptr = (ptr + N) % S; size = min(size + N, S); obs = o2t; total += N; hist += infos
        if total >= a.warmup:
            for _ in range(a.utd * N if a.utd else a.updates):    # DroQ: --utd 20 = 20 critic updates per env step
                j = torch.randint(0, size, (a.batch,), device=dev); alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, lp2, _ = pi.sample(Bn[j]); qn = qt(pi.norm(Bn[j]), a2).min(-1)[0] - alpha * lp2
                    y = Br[j] + a.gamma * (1 - Bd[j]) * qn
                q = qf(pi.norm(Bo[j]), Ba[j]); lq = ((q - y[:, None]) ** 2).mean()
                oq.zero_grad(); lq.backward(); oq.step()
                with torch.no_grad():
                    for p, pt in zip(qf.parameters(), qt.parameters()): pt.mul_(1 - a.tau).add_(a.tau * p)
                st.append(lq.detach())                      # no per-update GPU sync (matters at DroQ's UTD 20)
            pa, lp, std = pi.sample(Bo[j]); lpi = (alpha * lp - qf(pi.norm(Bo[j]), pa).mean(-1)).mean()
            opi.zero_grad(); lpi.backward(); opi.step()
            la = -(log_alpha * (lp.detach() + target_ent)).mean(); oa.zero_grad(); la.backward(); oa.step()
        it += 1
        if it % a.log_every == 0:
            rec = hist[-200:]
            row = dict(iter=it, steps=total, time_min=(time.time() - t0) / 60, fps=total / (time.time() - t0), episodes=len(rec),
                       ret=np.mean([e["ret"] for e in rec]) if rec else 0, policy_loss=lpi.item() if total >= a.warmup else 0,
                       value_loss=torch.stack(st).mean().item() if st else 0, alpha=log_alpha.exp().item(), std=std.mean().item() if total >= a.warmup else 1.0)
            for k in ("f1", "precision", "recall", "energy", "notes", "right_finger", "fingers_used"):
                row[k] = np.mean([e[k] for e in rec if k in e]) if rec else np.nan
            row["level"] = 0; row["n_cur"] = len(rec); row["unstable"] = np.mean([e["unstable"] for e in rec]) if rec else 0
            if W is None: W = csv.DictWriter(logf, fieldnames=list(row)); W.writeheader()
            W.writerow(row); logf.flush(); st = []; hist = hist[-400:]
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            ck = dict(model=pi.state_dict(), obs_dim=O, act_dim=A, iter=it, steps=total, level=0, reward_v=a.reward_v, weighted=False,
                      piece=a.piece, obs_v=a.obs_v, algo="sac", task="piano")
            torch.save(ck, os.path.join(a.out, "piano_last.pt"))
            if row["time_min"] >= next_ck: torch.save(ck, os.path.join(a.out, f"piano_{it:05d}.pt")); next_ck += a.ck_minutes
            if a.max_minutes and row["time_min"] > a.max_minutes: break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--piece", required=True); ap.add_argument("--reward_v", default="p4"); ap.add_argument("--obs_v", default="events")
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--per_worker", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--updates", type=int, default=12, help="critic updates per vector step (12 envs: UTD 1)"); ap.add_argument("--utd", type=int, default=0, help="DroQ update-to-data ratio; overrides --updates")
    ap.add_argument("--drop", type=float, default=0.01); ap.add_argument("--alpha0", type=float, default=0.1); ap.add_argument("--ent_frac", type=float, default=0.5)
    ap.add_argument("--buffer", type=int, default=1_000_000); ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--max_minutes", type=float, default=300); ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--ck_minutes", type=float, default=15)
    train(ap.parse_args())
