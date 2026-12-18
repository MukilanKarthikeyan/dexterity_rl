"""Minimal PPO (teacher) with subprocess MuJoCo workers and a GPU policy."""
import os, sys, time, json, csv, argparse, numpy as np, torch, torch.nn as nn, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))


def worker(remote, seeds, spawn_r, pool_path=None, p_pool=0.0, env_kw=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import env as E, pickle
    kw = dict(env_kw or {}); task = kw.pop("task", "chopsticks")
    if task == "pickup":
        import pickup_env as PE; envs = [PE.PickupEnv(seed=s, grip=kw.get("grip", "current")) for s in seeds]
    elif task == "sort":
        import sort_env as SE; envs = [SE.SortEnv(seed=s, grip=kw.get("grip", "current")) for s in seeds]
    else:
        envs = [E.ChopstickEnv(seed=s, **kw) for s in seeds]
    pool = pickle.load(open(pool_path, "rb")) if pool_path else None
    for e in envs: e.spawn_r = spawn_r; e.start_pool = pool; e.p_start_pool = p_pool
    obs = [e.reset() for e in envs]
    remote.send((np.stack(obs), envs[0].obs_dim, envs[0].act_dim))
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            out_o, out_r, out_d, out_t, infos = [], [], [], [], []
            for e, a in zip(envs, data):
                o, r, d, info = e.step(a)
                term_obs = o
                if d: infos.append(info); o = e.reset()
                out_o.append(o); out_r.append(r); out_d.append(d); out_t.append(info.get("timeout", 0.0) if d else 0.0)
                if d and info.get("timeout", 0.0): out_o[-1] = o; infos[-1]["term_obs"] = term_obs
            remote.send((np.stack(out_o), np.array(out_r), np.array(out_d), np.array(out_t), infos))
        elif cmd == "spawn_r":
            for e in envs: e.spawn_r = data
            remote.send(None)
        elif cmd == "set":
            for e in envs:
                for k, v in data.items(): setattr(e, k, v)
            remote.send(None)
        elif cmd == "close":
            remote.close(); break


class VecEnv:
    def __init__(self, n_workers, per_worker, seed=0, spawn_r=0.06, pool_path=None, p_pool=0.0, env_kw=None):
        self.remotes, self.procs = [], []
        ctx = mp.get_context("fork")
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, [seed * 1000 + w * per_worker + i for i in range(per_worker)], spawn_r, pool_path, p_pool, env_kw), daemon=True)
            p.start(); self.remotes.append(a); self.procs.append(p)
        res = [r.recv() for r in self.remotes]
        self.obs = np.concatenate([r[0] for r in res]); self.obs_dim, self.act_dim = res[0][1], res[0][2]
        self.per = per_worker; self.n = n_workers * per_worker

    def step(self, act):
        for i, r in enumerate(self.remotes): r.send(("step", act[i * self.per:(i + 1) * self.per]))
        res = [r.recv() for r in self.remotes]
        self.obs = np.concatenate([x[0] for x in res])
        return self.obs, np.concatenate([x[1] for x in res]), np.concatenate([x[2] for x in res]), np.concatenate([x[3] for x in res]), [i for x in res for i in x[4]]

    def set_attr(self, **kw):
        for r in self.remotes: r.send(("set", kw))
        for r in self.remotes: r.recv()

    def set_spawn_r(self, v):
        for r in self.remotes: r.send(("spawn_r", v))
        for r in self.remotes: r.recv()

    def close(self):
        for r in self.remotes: r.send(("close", None))


class RunningNorm(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("var", torch.ones(dim)); self.register_buffer("count", torch.tensor(1e-4))
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean; tot = self.count + bc
        self.mean += d * bc / tot; self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot; self.count = tot
    def forward(self, x): return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -5, 5)


def mlp(i, o, h=(512, 256, 128)):
    L = []; d = i
    for k in h: L += [nn.Linear(d, k), nn.ELU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.norm = RunningNorm(obs_dim); self.pi = mlp(obs_dim, act_dim); self.v = mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))
        nn.init.uniform_(self.pi[-1].weight, -1e-3, 1e-3); nn.init.zeros_(self.pi[-1].bias)
    def dist(self, o):
        x = self.norm(o); mu = self.pi(x)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu)), self.v(x).squeeze(-1)
    def act_mean(self, o): return self.pi(self.norm(o))


def load_padded(ac, sd):
    """Load a state dict whose obs_dim is smaller than ac's (e.g. the 142-D chopstick teacher into the 162-D sort policy):
    the old inputs keep their weights and normaliser stats, the extra inputs start with zero weights and unit stats.
    The normaliser count is capped so the stats re-adapt quickly to the new task's distribution."""
    own = ac.state_dict()
    for k, v in sd.items():
        t = own[k]
        if v.shape == t.shape: t.copy_(v); continue
        n = v.shape[-1]
        if k == "norm.mean": t.zero_(); t[:n] = v
        elif k == "norm.var": t.fill_(1.0); t[:n] = v
        elif k.endswith("0.weight"): t.zero_(); t[:, :n] = v
        else: raise ValueError(f"cannot pad {k}: {tuple(v.shape)} -> {tuple(t.shape)}")
    own["norm.count"].clamp_(max=1e5)
    ac.load_state_dict(own)


def train(args):
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    env_kw = dict(grip=args.grip, hand=args.hand, obj_set=args.obj_set)
    if args.task != "chopsticks": env_kw["task"] = args.task
    level = 0
    venv = VecEnv(args.workers, args.per_worker, args.seed, spawn_r=0.02, pool_path=args.pool, p_pool=args.p_pool, env_kw=env_kw)
    spawn_r = args.spawn_r; lift_t = args.lift_start
    venv.set_attr(drop_pen=args.drop_pen, slip_pen=args.slip_pen)
    venv.set_attr(spawn_r=spawn_r, lift_target=lift_t, obj_p=np.array([float(x) for x in args.obj_w.split(",")]) / sum(float(x) for x in args.obj_w.split(",")))
    ac = ActorCritic(venv.obs_dim, venv.act_dim).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location=dev, weights_only=False)["model"]
        if sd["norm.mean"].shape[0] != venv.obs_dim: load_padded(ac, sd); print(f"warm start {args.init}: obs {sd['norm.mean'].shape[0]} -> {venv.obs_dim} (zero-padded)", flush=True)
        else: ac.load_state_dict(sd)
    help_ = args.help_start; help_n = 0
    if args.task == "sort": venv.set_attr(level=args.level, p_carry=args.p_carry, assist=args.assist, help=help_); level = args.level
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    lr = args.lr; N, T = venv.n, args.horizon
    log_f = open(os.path.join(args.out, "train_log.csv"), "w", newline=""); W = None
    obs = torch.tensor(venv.obs, dtype=torch.float32, device=dev)
    total, t0, best = 0, time.time(), -1.0
    ep_hist = []
    for it in range(args.iters):
        B = {k: [] for k in ["o", "a", "lp", "r", "d", "v"]}
        with torch.no_grad():
            for t in range(T):
                ac.norm.update(obs)
                dist, v = ac.dist(obs); a = dist.sample(); lp = dist.log_prob(a).sum(-1)
                o2, r, d, tout, infos = venv.step(a.cpu().numpy())
                r = torch.tensor(r, dtype=torch.float32, device=dev)
                if tout.any():   # bootstrap through time-limit truncation
                    k = 0
                    for idx in np.nonzero(tout)[0]:
                        info = next(i for i in infos if "term_obs" in i and not i.get("_used")); info["_used"] = True
                        _, vt = ac.dist(torch.tensor(info["term_obs"], dtype=torch.float32, device=dev)[None])
                        r[idx] += args.gamma * vt[0]
                for k, x in zip(["o", "a", "lp", "r", "d", "v"], [obs, a, lp, r, torch.tensor(d, dtype=torch.float32, device=dev), v]): B[k].append(x)
                obs = torch.tensor(o2, dtype=torch.float32, device=dev)
                ep_hist += [{k: v for k, v in i.items() if k not in ("term_obs", "_used")} for i in infos]
            _, v_last = ac.dist(obs)
        O, A, LP, R, D, V = [torch.stack(B[k]) for k in ["o", "a", "lp", "r", "d", "v"]]
        adv = torch.zeros_like(R); g = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else V[t + 1]
            delta = R[t] + args.gamma * nv * (1 - D[t]) - V[t]
            g = delta + args.gamma * args.lam * (1 - D[t]) * g; adv[t] = g
        RET = adv + V
        O, A, LP, RET, ADV, V0 = O.flatten(0, 1), A.flatten(0, 1), LP.flatten(0, 1), RET.flatten(), adv.flatten(), V.flatten()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        stats = []
        for ep in range(args.epochs):
            perm = torch.randperm(O.shape[0], device=dev)
            for mb in perm.chunk(args.minibatches):
                dist, v = ac.dist(O[mb]); lp = dist.log_prob(A[mb]).sum(-1); ratio = (lp - LP[mb]).exp()
                pl = -torch.min(ratio * ADV[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * ADV[mb]).mean()
                vc = V0[mb] + (v - V0[mb]).clamp(-args.clip, args.clip)
                vl = torch.max((v - RET[mb]) ** 2, (vc - RET[mb]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pl + args.vcoef * vl - args.ent * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 1.0); opt.step()
                with torch.no_grad(): kl = (LP[mb] - lp).mean().item()
                if kl > 2 * args.kl: lr = max(1e-5, lr / 1.5)
                elif kl < args.kl / 2: lr = min(1e-3, lr * 1.5)
                for gp in opt.param_groups: gp["lr"] = lr
                stats.append((pl.item(), vl.item(), ent.item(), kl))
        total += N * T
        recent = [e for e in ep_hist if not e.get("from_pool")][-400:]
        recent_pool = [e for e in ep_hist if e.get("from_pool")][-400:]
        sr = float(np.mean([e["success"] for e in recent])) if recent else 0.0
        # curriculum: widen the spawn disc as success improves
        # curriculum: first raise the success height 3 -> 6 cm, then widen the spawn disc
        if args.task in ("pickup", "sort"):    # curriculum levels: success measured at the current level only
            cur = [e for e in recent if e.get("level") == level]
            sr = float(np.mean([e["success"] for e in cur])) if cur else 0.0
            if len(cur) >= 150 and sr > args.adv_at and level < (3 if args.task == "pickup" else 2):
                level += 1; venv.set_attr(level=level); ep_hist = []; recent = []
            elif args.task == "sort" and args.help_step > 0 and help_ > 0 and level == (3 if args.task == "pickup" else 2):
                help_n += 1      # v5: once the top level is solved, turn the scripted carry/release down a notch (min 40 iters per notch)
                if len(cur) >= 150 and sr > args.help_at and help_n >= 40:
                    torch.save(dict(model=ac.state_dict(), obs_dim=venv.obs_dim, act_dim=venv.act_dim, iter=it, steps=total, success=sr, env_kw=env_kw, level=level, help=help_),
                               os.path.join(args.out, f"teacher_help{help_:.2f}.pt"))
                    help_ = round(max(0.0, help_ - args.help_step), 3); help_n = 0; venv.set_attr(help=help_); ep_hist = []; recent = []; best = -1
        elif recent and len(recent) >= 200 and sr > args.adv_at:
            adv = True
            if lift_t < 0.06 - 1e-9: lift_t = round(min(0.06, lift_t + 0.01), 3); venv.set_attr(lift_target=lift_t)
            elif spawn_r < 0.06 - 1e-9: spawn_r = round(min(0.06, spawn_r + 0.01), 3); venv.set_attr(spawn_r=spawn_r)
            else: adv = False      # final stage: nothing to advance (v5/v6 bug: history was wiped here every iteration, biasing logged success to short episodes)
            if adv: ep_hist = [e for e in ep_hist if e.get("from_pool")]; recent = []
        st = np.mean(stats, 0)
        row = dict(iter=it, steps=total, time_min=(time.time() - t0) / 60, fps=total / (time.time() - t0), episodes=len(recent),
                   ret=np.mean([e["ret"] for e in recent]) if recent else 0, success=sr,
                   max_lift_cm=100 * np.mean([e["max_lift"] for e in recent]) if recent else 0,
                   drop_chopstick=np.mean([e["drop_cs"] for e in recent]) if recent else 0,
                   drop_object=np.mean([e["drop_obj"] for e in recent]) if recent else 0,
                   pinch_force_N=np.mean([e["f_pinch"] for e in recent if e["f_pinch"] > 0]) if any(e["f_pinch"] > 0 for e in recent) else 0,
                   peak_force_N=np.mean([e["fmax"] for e in recent]) if recent else 0,
                   ep_len=np.mean([e["len"] for e in recent]) if recent else 0, unstable=np.mean([e.get("unstable", 0) for e in recent]) if recent else 0, pinch_frac=np.mean([e.get("pinch_frac", 0) for e in recent]) if recent else 0,
                   policy_loss=st[0], value_loss=st[1], entropy=st[2], kl=st[3], lr=lr, std=ac.log_std.exp().mean().item(), spawn_r=spawn_r, lift_target=lift_t, level=level)
        if args.task == "sort":
            row["help"] = help_
            for k in ("cleared", "over", "released_in", "wrong", "flicked", "hand_touch", "back_in_src", "min_dxy_cm"):
                v = [e.get(k, 0) for e in recent]; v = [x for x in v if x == x]; row[k] = float(np.mean(v)) if v else float("nan")
        row["success_from_pinch_start"] = float(np.mean([e["success"] for e in recent_pool])) if recent_pool else np.nan
        for o in ["cylinder", "cube", "sphere", "pill"]:
            sub = [e["success"] for e in recent if e["obj"] == o]; row["succ_" + o] = float(np.mean(sub)) if sub else np.nan
        if W is None: W = csv.DictWriter(log_f, fieldnames=list(row)); W.writeheader()
        W.writerow(row); log_f.flush()
        if it % 5 == 0:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k in
                  ("iter", "steps", "time_min", "fps", "ret", "success", "success_from_pinch_start", "max_lift_cm", "pinch_frac", "drop_chopstick", "drop_object", "pinch_force_N", "kl", "std", "spawn_r", "lift_target", "level", "help", "cleared", "over", "released_in", "wrong", "hand_touch", "min_dxy_cm")), flush=True)
        ck = dict(model=ac.state_dict(), obs_dim=venv.obs_dim, act_dim=venv.act_dim, iter=it, steps=total, success=sr, spawn_r=spawn_r, lift_target=lift_t, env_kw=env_kw, level=level, help=help_ if args.task == "sort" else None)
        if it % 50 == 0: torch.save(ck, os.path.join(args.out, f"teacher_{it:05d}.pt"))
        if recent and len(recent) >= 200 and spawn_r >= 0.06 and sr > best: best = sr; torch.save(ck, os.path.join(args.out, "teacher_best.pt"))
        torch.save(ck, os.path.join(args.out, "teacher_last.pt"))
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes: break
        if args.max_steps and total >= args.max_steps: break         # step-matched ablation budget
    venv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/teacher"); ap.add_argument("--workers", type=int, default=13); ap.add_argument("--per_worker", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=96); ap.add_argument("--iters", type=int, default=100000); ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--gamma", type=float, default=0.99); ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2); ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--vcoef", type=float, default=1.0); ap.add_argument("--ent", type=float, default=0.0); ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pool", default=None); ap.add_argument("--p_pool", type=float, default=0.0)
    ap.add_argument("--init", default=None); ap.add_argument("--spawn_r", type=float, default=0.02); ap.add_argument("--lift_start", type=float, default=0.03)
    ap.add_argument("--obj_w", default="1,1,1,2"); ap.add_argument("--adv_at", type=float, default=0.4); ap.add_argument("--drop_pen", type=float, default=15.0); ap.add_argument("--slip_pen", type=float, default=0.0)
    ap.add_argument("--grip", default="current", choices=["current", "textbook"]); ap.add_argument("--hand", default="open", choices=["open", "fixed"])
    ap.add_argument("--task", default="chopsticks", choices=["chopsticks", "pickup", "sort"]); ap.add_argument("--level", type=int, default=0, help="sort: starting curriculum level (distractors)")
    ap.add_argument("--assist", type=float, default=0.0, help="sort: >0 = scripted carry/place scaffold, policy wrist action scaled by this as a residual")
    ap.add_argument("--help_start", type=float, default=1.0, help="sort: initial strength of the scripted carry/release (with --assist)")
    ap.add_argument("--help_step", type=float, default=0.0, help="sort: lower help by this each time the top level is solved (> --help_at)")
    ap.add_argument("--help_at", type=float, default=0.45)
    ap.add_argument("--p_carry", type=float, default=0.0, help="sort: fraction of episodes started mid-carry (data/sort_carry_states.pkl)")
    ap.add_argument("--obj_set", default="small", choices=["small", "medium"]); ap.add_argument("--max_steps", type=float, default=0, help="stop after this many env steps (0 = no limit)")
    train(ap.parse_args())
