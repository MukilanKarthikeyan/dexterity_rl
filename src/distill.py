"""Teacher -> student distillation with DAgger.
Student input: 4 RGB cameras (96x96) + proprioception only.  Teacher: privileged-state PPO policy (labels actions)."""
import os, sys, time, csv, argparse, numpy as np, torch, torch.nn as nn, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from ppo import ActorCritic

IMG = 96


def worker(remote, seeds, task="chopsticks", sort_kw=None):
    os.environ["MUJOCO_GL"] = "egl"
    import env as E
    if task == "sort":
        # bowl sorting: the student also gets the instruction "which class to sort" (one-hot), since with distractors in the
        # source bowl the target is otherwise ambiguous; the scripted carry/release (help) is applied inside the env as in training
        from sort_env import SortEnv, CLASSES
        envs = []
        for s in seeds:
            e = SortEnv(seed=s, render=True, img=IMG, level=sort_kw["level"]); e.assist = sort_kw["assist"]; e.help = sort_kw["help"]; e.spawn_r = 0.06
            envs.append(e)
        def pack(e): return e._obs_teacher_safe(), np.r_[e.proprio(), [float(e.target_bowl == "bowl_" + c) for c in CLASSES]], e.render_cams()
    else:
        envs = [E.ChopstickEnv(seed=s, render=True, img=IMG) for s in seeds]
        def pack(e): return e._obs_teacher_safe(), e.proprio(), e.render_cams()
    for e in envs: e.reset()
    remote.send([pack(e) for e in envs])
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            out = []
            for e, a in zip(envs, data):
                _, r, d, info = e.step(a)
                if d: e.reset()
                out.append((*pack(e), r, d, info if d else None))
            remote.send(out)
        elif cmd == "close": break


class Vec:
    def __init__(self, nw, per, seed, task="chopsticks", sort_kw=None):
        ctx = mp.get_context("fork"); self.rs = []; self.per = per
        for w in range(nw):
            a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, [seed + w * per + i for i in range(per)], task, sort_kw), daemon=True).start(); self.rs.append(a)
        self.cur = [x for r in self.rs for x in r.recv()]
    def step(self, acts):
        for i, r in enumerate(self.rs): r.send(("step", acts[i * self.per:(i + 1) * self.per]))
        out = [x for r in self.rs for x in r.recv()]
        self.cur = [(o[0], o[1], o[2]) for o in out]
        return out
    def close(self):
        for r in self.rs: r.send(("close", None))


class Student(nn.Module):
    """shared CNN per camera + learned camera embedding -> fuse with proprio -> GRU -> action"""
    def __init__(self, prop_dim, act_dim, ncam=4, feat=128, hid=256):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
                                 nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(),
                                 nn.Flatten(), nn.Linear(64 * 6 * 6, feat), nn.ELU())
        self.cam_emb = nn.Parameter(torch.zeros(ncam, feat))
        self.prop = nn.Sequential(nn.Linear(prop_dim, 128), nn.ELU())
        self.fuse = nn.Sequential(nn.Linear(ncam * feat + 128, hid), nn.ELU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, 256), nn.ELU(), nn.Linear(256, act_dim))
        self.register_buffer("p_mean", torch.zeros(prop_dim)); self.register_buffer("p_std", torch.ones(prop_dim))

    def forward(self, img, prop, h=None):
        """img: (B,T,4,H,W,3) uint8, prop: (B,T,P)"""
        B, T, C = img.shape[:3]
        x = img.reshape(B * T * C, *img.shape[3:]).permute(0, 3, 1, 2).float() / 255.0 - 0.5
        f = (self.cnn(x).reshape(B * T, C, -1) + self.cam_emb).reshape(B, T, -1)
        p = self.prop((prop - self.p_mean) / self.p_std)
        z, h = self.gru(self.fuse(torch.cat([f, p], -1)), h)
        return self.head(z), h


def augment(img):
    """per-sequence colour/brightness jitter + small pixel shifts (simple sim2real-style randomisation)."""
    B = img.shape[0]; x = img.float()
    x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, 1, 3, device=img.device)) + 20 * (torch.rand(B, 1, 1, 1, 1, 1, device=img.device) - 0.5)
    dx, dy = np.random.randint(-3, 4, 2)
    x = torch.roll(x, shifts=(int(dx), int(dy)), dims=(3, 4))
    return x.clamp(0, 255)


def run(args):
    dev = torch.device("cuda"); os.makedirs(args.out, exist_ok=True)
    ck = torch.load(args.teacher, map_location=dev, weights_only=False)
    teacher = ActorCritic(ck["obs_dim"], ck["act_dim"]).to(dev); teacher.load_state_dict(ck["model"]); teacher.eval()
    vec = Vec(args.workers, args.per_worker, seed=10_000, task=args.task, sort_kw=dict(level=args.level, assist=args.assist, help=args.help))
    N = args.workers * args.per_worker; P = len(vec.cur[0][1]); A = ck["act_dim"]
    student = Student(P, A).to(dev); opt = torch.optim.Adam(student.parameters(), lr=3e-4)
    L = args.seq
    # replay of fixed-length sequences (uint8 images kept on CPU)
    cap = args.buffer_seqs
    BI = torch.zeros((cap, L, 4, IMG, IMG, 3), dtype=torch.uint8); BP = torch.zeros((cap, L, P)); BA = torch.zeros((cap, L, A)); BM = torch.zeros((cap, L))
    nbuf, wptr = 0, 0
    logf = open(os.path.join(args.out, "distill_log.csv"), "w", newline=""); W = None
    t0 = time.time(); best = -1
    seq_i = [[] for _ in range(N)]; seq_p = [[] for _ in range(N)]; seq_a = [[] for _ in range(N)]
    h = torch.zeros(1, N, 256, device=dev)
    for rnd in range(args.rounds):
        beta = max(0.0, 1.0 - rnd / args.beta_rounds)        # prob. the teacher drives an env this round (DAgger mixing)
        drive_teacher = np.random.rand(N) < beta
        infos = []; prop_all = []
        student.eval()
        for t in range(args.steps_per_round):
            to = torch.tensor(np.stack([c[0] for c in vec.cur]), dtype=torch.float32, device=dev)
            pr = torch.tensor(np.stack([c[1] for c in vec.cur]), dtype=torch.float32, device=dev)
            im = torch.tensor(np.stack([c[2] for c in vec.cur]), device=dev)
            with torch.no_grad():
                a_t = teacher.act_mean(to).clamp(-1, 1)
                a_s, h = student(im[:, None], pr[:, None], h); a_s = a_s[:, 0].clamp(-1, 1)
            act = torch.where(torch.tensor(drive_teacher, device=dev)[:, None], a_t, a_s).cpu().numpy()
            for i, c in enumerate(vec.cur):
                seq_i[i].append(torch.from_numpy(c[2])); seq_p[i].append(pr[i].cpu()); seq_a[i].append(a_t[i].cpu())
            prop_all.append(pr.cpu())
            out = vec.step(act)
            for i, o in enumerate(out):
                if o[4] or len(seq_i[i]) == L:
                    n = len(seq_i[i]); k = wptr % cap
                    BI[k, :n] = torch.stack(seq_i[i]); BP[k, :n] = torch.stack(seq_p[i]); BA[k, :n] = torch.stack(seq_a[i]); BM[k] = 0; BM[k, :n] = 1
                    wptr += 1; nbuf = min(nbuf + 1, cap); seq_i[i], seq_p[i], seq_a[i] = [], [], []
                if o[4]:
                    h[:, i] = 0
                    if not drive_teacher[i]: infos.append(o[5])
        if rnd == 0:
            allp = torch.cat(prop_all); student.p_mean.copy_(allp.mean(0).to(dev)); student.p_std.copy_(allp.std(0).clamp_min(1e-3).to(dev))
        # train on aggregated data (sequences restart the GRU from zero: same as episode/chunk boundaries at rollout)
        student.train(); losses = []
        for _ in range(args.updates_per_round):
            idx = torch.randint(0, nbuf, (args.batch,))
            im = augment(BI[idx].to(dev, non_blocking=True)); pr = BP[idx].to(dev); a = BA[idx].to(dev); msk = BM[idx].to(dev)
            pred, _ = student(im, pr)
            loss = (((pred - a) ** 2).mean(-1) * msk).sum() / msk.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step(); losses.append(loss.item())
        sr = float(np.mean([i["success"] for i in infos])) if infos else float("nan")
        row = dict(round=rnd, time_min=(time.time() - t0) / 60, beta=beta, buffer_seqs=nbuf, bc_loss=float(np.mean(losses)),
                   student_episodes=len(infos), student_success=sr,
                   student_drop_chopstick=float(np.mean([i["drop_cs"] for i in infos])) if infos else float("nan"),
                   student_drop_object=float(np.mean([i["drop_obj"] for i in infos])) if infos else float("nan"),
                   student_max_lift_cm=100 * float(np.mean([i["max_lift"] for i in infos])) if infos else float("nan"))
        if W is None: W = csv.DictWriter(logf, fieldnames=list(row)); W.writeheader()
        W.writerow(row); logf.flush(); print(row, flush=True)
        ckpt = dict(model=student.state_dict(), prop_dim=P, act_dim=A, round=rnd, success=sr, task=args.task,
                    sort_kw=dict(level=args.level, assist=args.assist, help=args.help) if args.task == "sort" else None)
        torch.save(ckpt, os.path.join(args.out, "student_last.pt"))
        if rnd % 5 == 0: torch.save(ckpt, os.path.join(args.out, f"student_{rnd:03d}.pt"))
        if infos and len(infos) >= 20 and beta == 0 and sr > best: best = sr; torch.save(ckpt, os.path.join(args.out, "student_best.pt"))
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes: break
    vec.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True); ap.add_argument("--out", default="runs/student")
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--per_worker", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=60); ap.add_argument("--beta_rounds", type=int, default=6)
    ap.add_argument("--steps_per_round", type=int, default=200); ap.add_argument("--updates_per_round", type=int, default=150)
    ap.add_argument("--seq", type=int, default=32); ap.add_argument("--batch", type=int, default=24); ap.add_argument("--buffer_seqs", type=int, default=5000)
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--task", default="chopsticks", choices=["chopsticks", "sort"])
    ap.add_argument("--level", type=int, default=2); ap.add_argument("--assist", type=float, default=0.3); ap.add_argument("--sort_help", dest="help", type=float, default=1.0)
    run(ap.parse_args())
