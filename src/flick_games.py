"""Game layer on top of the flick skill.
carrom:   a coin is placed on a 0.74 m board with rails; a ghost-ball planner picks the striker velocity that sends the coin into a
          far corner pocket; the flick policy (or an ideal flick that sets the velocity directly) executes it; physics runs 3 s.
football: goalposts (12 cm apart, crossbar 8 cm up) at 25-50 cm; a launch table from free-flight drag simulations picks the
          launch velocity; success = the triangle crosses the goal plane between the uprights and above the bar.
Writes eval json + videos."""
import os, sys, json, argparse, numpy as np, mujoco, cv2, torch
sys.path.insert(0, os.path.dirname(__file__))
import flick_env as FE, flick_scene as FS

G = 9.81


# ---------------------------------------------------------------- carrom
def pockets(e):
    c = np.array([e.home[0] + FS.BOARD / 2 - 0.10, e.home[1]]); h = FS.BOARD / 2 - FS.POCKET_R
    return {"far_left": c + [h, h], "far_right": c + [h, -h]}


def carrom_layout(e, rng):
    """coin somewhere in the far half; pick the far pocket with the smaller cut angle."""
    s = e.d.xpos[e.obj["striker"][0]][:2].copy(); P = pockets(e)
    for _ in range(100):
        coin = np.array([rng.uniform(0.30, 0.55), rng.uniform(-0.22, 0.22)])
        best = None
        for name, p in P.items():
            u = (p - coin) / np.linalg.norm(p - coin); ghost = coin - u * (FS.STRIKER_R + FS.COIN_R)
            dvec = ghost - s; dirn = dvec / np.linalg.norm(dvec); cut = np.degrees(np.arccos(np.clip(dirn @ u, -1, 1)))
            yaw = np.degrees(np.arctan2(dirn[1], dirn[0]))
            if cut < 45 and abs(yaw) < 16 and (best is None or cut < best[1]): best = (name, cut, ghost, dirn, u, p)
        if best: return coin, best
    return None, None


def carrom_speed(e, s, ghost, coin, pocket, cut_deg, k):
    mu = e.m.geom_friction[e.surface, 0]
    Ds, Dc = np.linalg.norm(ghost - s), np.linalg.norm(pocket - coin)
    vc = k * np.sqrt(2 * mu * G * Dc)                       # coin speed needed to reach the pocket, with margin k
    ms, mc, rest = e.m.body_mass[e.obj["striker"][0]], FS.COIN_M, 0.8
    vs_contact = vc * (ms + mc) / ((1 + rest) * ms * max(np.cos(np.radians(cut_deg)), 0.3))
    return float(np.sqrt(vs_contact ** 2 + 2 * mu * G * Ds))


class ShotSim:
    """discs-only copy of the board (no hand): the planner tries shots here, like a player who knows how the board plays."""
    def __init__(self, e):
        self.e = e; self.m = FS.build(home=tuple(e.home), rails=True, hand=False).compile(); self.d = mujoco.MjData(self.m)
        self.sync()

    def sync(self):
        em, m = self.e.m, self.m
        for i in range(m.ngeom):
            n = m.geom(i).name
            if n: m.geom_friction[i] = em.geom_friction[em.geom(n).id]
        for n in ["striker", "coin0"]: m.body_mass[m.body(n).id] = em.body_mass[em.body(n).id]
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def shoot(self, s, v, coin, pocket, T=3.0):
        m, d = self.m, self.d; mujoco.mj_resetData(m, d)
        for k, (nm, p) in enumerate([("striker", [s[0], s[1], FS.STRIKER_HH]), ("coin0", [coin[0], coin[1], FS.COIN_HH])]):
            qa = m.joint(nm + "_free").qposadr[0]; d.qpos[qa:qa + 7] = p + [1, 0, 0, 0]
        for k, nm in enumerate(["coin1", "coin2", "football"]):
            qa = m.joint(nm + "_free").qposadr[0]; d.qpos[qa:qa + 7] = [3 + k, 3, 0.5, 1, 0, 0, 0]
        da = m.joint("striker_free").dofadr[0]; d.qvel[da:da + 3] = v
        cb = m.body("coin0").id; best = 9.0
        while d.time < T:
            mujoco.mj_step(m, d); dist = np.linalg.norm(d.xpos[cb][:2] - pocket); best = min(best, dist)
            if dist < FS.POCKET_R: return True, 0.0
            if d.time > 0.3 and np.linalg.norm(d.qvel[m.joint("coin0_free").dofadr[0]:][:2]) < 1e-3 and np.linalg.norm(d.qvel[da:da + 2]) < 1e-3: break
        return False, best


def carrom_plan(sim, s, coin, plan, k=1.0, yaw_lim=np.radians(17)):
    name, cut, ghost, dirn, u, pocket = plan
    sp0 = carrom_speed(sim.e, s, ghost, coin, pocket, cut, k=k); base = np.arctan2(dirn[1], dirn[0])
    offs = np.radians(np.arange(-14, 14.1, 1.0)); mults = [1.0, 1.25, 1.6]
    ok = np.zeros((len(mults), len(offs)), bool)
    for i, mu in enumerate(mults):
        for j, o in enumerate(offs):
            yaw = base + o
            if abs(yaw) > yaw_lim: continue
            ok[i, j] = sim.shoot(s, sp0 * mu * np.array([np.cos(yaw), np.sin(yaw), 0]), coin, pocket)[0]
    for i, mu in enumerate(mults):              # slowest speed first; prefer the middle of the widest pocketing window
        if ok[i].any():
            robust = np.convolve(ok[i].astype(float), [1, 1, 1], "same"); j = int(np.argmax(robust + 0.01 * ok[i]))
            yaw = base + offs[j]
            return sp0 * mu * np.array([np.cos(yaw), np.sin(yaw), 0]), dict(window_deg=int(ok[i].sum()), aim_offset_deg=float(np.degrees(offs[j])))
    return None, dict(window_deg=0)


# ---------------------------------------------------------------- football
def flight_table(path):
    """free flight of the triangle (no hand) for a grid of launch speeds/elevations; crossing height at each distance."""
    if os.path.exists(path): return dict(np.load(path))
    e = FE.FlickEnv(seed=0, tasks=["football"]); m, d = e.m, e.d
    speeds, elevs, dists = np.arange(1.0, 4.51, 0.25), np.arange(10, 61, 5), np.arange(0.20, 0.61, 0.05)
    H = np.full((len(speeds), len(elevs), len(dists)), np.nan)
    b, qa, da, _ = e.obj["football"]
    for i, sp in enumerate(speeds):
        for j, el in enumerate(elevs):
            e.reset(task="football"); x0 = d.qpos[qa:qa + 3].copy()
            d.qpos[e.wq[2]] += 0.15; d.ctrl[e.wu[2]] += 0.15     # hand out of the way
            el_r = np.radians(el); d.qvel[da:da + 3] = sp * np.array([np.cos(el_r), 0, np.sin(el_r)]); d.qvel[da + 3:da + 6] = [0, -20.0, 0]
            prev = d.xpos[b].copy()
            for _ in range(1500):
                mujoco.mj_step(m, d); p = d.xpos[b]
                for k, D in enumerate(dists):
                    if prev[0] - x0[0] < D <= p[0] - x0[0] and np.isnan(H[i, j, k]): H[i, j, k] = p[2]
                if p[2] < 0.004 and d.time > 0.2: break
                prev = p.copy()
    T = dict(speeds=speeds, elevs=elevs, dists=dists, H=H); np.savez(path, **T); return T


def football_plan(T, D, z_target=0.14, z_lo=0.10, z_hi=0.22):
    """lowest-speed launch whose drag-simulated crossing height at distance D is inside the goal window."""
    k = int(np.argmin(np.abs(T["dists"] - D))); best = None
    for i, sp in enumerate(T["speeds"]):
        for j, el in enumerate(T["elevs"]):
            if sp > 3.5 or not 15 <= el <= 50: continue          # inside the flick skill's command range
            h = T["H"][i, j, k]
            if np.isfinite(h) and z_lo < h < z_hi:
                c = el / 10.0 + 0.3 * sp + 0.5 * abs(h - z_target)     # lowest launch angle first: the hand flicks flat more easily than steeply
                if best is None or c < best[0]: best = (c, sp, el)
    return None if best is None else (best[1], best[2])


# ---------------------------------------------------------------- shared
def hero(e, task):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if task == "carrom": cam.lookat[:] = [e.home[0] + 0.25, 0, 0]; cam.distance = 0.95; cam.azimuth = 200; cam.elevation = -48
    else: cam.lookat[:] = [e.home[0] + 0.30, 0, 0.08]; cam.distance = 0.75; cam.azimuth = 245; cam.elevation = -14
    return cam


def load_policy(path, dev):
    from ppo import ActorCritic
    ck = torch.load(path, map_location=dev, weights_only=False); ac = ActorCritic(ck["obs_dim"], ck["act_dim"]).to(dev)
    ac.load_state_dict(ck["model"]); ac.eval(); return ac


def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pol = load_policy(a.ckpt, dev) if a.ckpt else None
    os.makedirs(a.out, exist_ok=True)
    T = flight_table(os.path.join(FS.ROOT, "data/football_flight_table.npz")) if "football" in a.tasks else None
    e = FE.FlickEnv(seed=a.seed, tasks=a.tasks.split(","), rails=True); m, d = e.m, e.d
    vr = mujoco.Renderer(m, 360, 480); res = {}; sim = ShotSim(e)
    for task in a.tasks.split(","):
        rng = np.random.default_rng(a.seed + (task == "football")); out = []; nvid = 0
        for ep in range(a.episodes):
            e.rng = np.random.default_rng(10_000 * (task == "football") + ep + a.seed)
            e.reset(task=task); b, qa, da, _ = e.obj[e.task_obj]; s0 = d.xpos[b].copy()
            info = dict(task=task)
            if task == "carrom":
                coin, plan = carrom_layout(e, rng)
                cb, cqa, cda, _ = e.obj["coin0"]; d.qpos[cqa:cqa + 7] = [coin[0], coin[1], FS.COIN_HH, 1, 0, 0, 0]; d.qvel[cda:cda + 6] = 0
                name, cut = plan[0], plan[1]
                sim.sync(); cmd, pinfo = carrom_plan(sim, s0[:2], coin, plan, k=a.k)
                if cmd is None: continue          # no pocketing shot within the flick's aim range: re-rack
                e.cmd = cmd; info.update(cut_deg=cut, cmd_speed=float(np.linalg.norm(cmd)), pocket=name, **pinfo)
            else:
                D = rng.uniform(0.25, 0.50); yg = rng.uniform(-0.04, 0.04); xg = s0[0] + D
                for nm, p in [("goal_l", [xg, yg + 0.06, 0.08 + 0.09]), ("goal_r", [xg, yg - 0.06, 0.08 + 0.09])]: m.geom_pos[m.geom(nm).id] = p
                q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([1.0, 0, 0]), np.pi / 2)
                m.geom_pos[m.geom("goal_bar").id] = [xg, yg, 0.08]; m.geom_quat[m.geom("goal_bar").id] = q
                pl = football_plan(T, D)
                if pl is None: continue
                sp, el = pl; yaw = np.arctan2(yg - s0[1], D); el_r = np.radians(el)
                e.cmd = sp * np.array([np.cos(el_r) * np.cos(yaw), np.cos(el_r) * np.sin(yaw), np.sin(el_r)]); info.update(dist=D, cmd_speed=sp, elev=el)
            mujoco.mj_forward(m, d)
            frames = []; rec = nvid < a.videos
            def snap():
                if rec:
                    vr.update_scene(d, hero(e, task)); fr = vr.render()[:, :, ::-1].copy()
                    cv2.putText(fr, f"{task}  t={d.time:4.2f}s  cmd {np.linalg.norm(e.cmd):.2f} m/s", (8, 20), 0, 0.5, (255, 255, 255), 1); frames.append(fr)
            o = e.obs(); done = False; fi = {}
            if pol is None:          # ideal flick: give the object the commanded velocity directly, hand lifted clear
                d.qpos[e.wq[2]] += 0.08; d.ctrl[e.wu[2]] += 0.08; e.wrist_tgt[2] += 0.08
                d.qvel[da:da + 3] = e.cmd; mujoco.mj_forward(m, d); fi = dict(launched=1.0, speed=float(np.linalg.norm(e.cmd)), ang_err_deg=0.0)
            else:
                while not done:
                    with torch.no_grad(): act = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0].clamp(-1, 1).cpu().numpy()
                    o, r, done, fi = e.step(act)
                    if e.t % 2 == 0: snap()
            info.update({k: fi.get(k) for k in ["launched", "speed", "ang_err_deg", "touches", "push_steps"] if k in fi})
            # let the shot play out
            ok = False; t_end = d.time + (3.0 if task == "carrom" else 1.2); prev = d.xpos[b].copy(); k = 0
            while d.time < t_end and not ok:
                mujoco.mj_step(m, d); k += 1
                if task == "carrom":
                    c = d.xpos[e.obj["coin0"][0]][:2]
                    for nm, p in pockets(e).items():
                        if np.linalg.norm(c - p) < FS.POCKET_R: ok = True; info["pocketed_in"] = nm
                else:
                    p = d.xpos[b]
                    if prev[0] < xg <= p[0]:
                        info["cross_y"], info["cross_z"] = float(p[1] - yg), float(p[2])
                        ok = abs(p[1] - yg) < 0.06 and 0.08 < p[2] < 0.26
                        break
                    prev = p.copy()
                if k % 10 == 0: snap()
            info["success"] = float(ok); out.append(info)
            if rec and frames:
                pth = os.path.join(a.out, f"{task}_{ep}_{'success' if ok else 'miss'}.webm")
                w = cv2.VideoWriter(pth, cv2.VideoWriter_fourcc(*"VP80"), 25, (frames[0].shape[1], frames[0].shape[0]))
                for fr in frames: w.write(fr)
                w.release(); nvid += 1
        sr = float(np.mean([x["success"] for x in out])) if out else 0.0
        res[task] = dict(success=sr, episodes=len(out), launched=float(np.mean([x.get("launched", 0) or 0 for x in out])), detail=out)
        print(f"{task:9s} {'policy' if pol else 'ideal flick'}  success {sr:.2f} over {len(out)}", flush=True)
    json.dump(dict(ckpt=a.ckpt, k=a.k, results=res), open(os.path.join(a.out, "games.json"), "w"), default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="carrom,football"); ap.add_argument("--episodes", type=int, default=40); ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--k", type=float, default=1.0)
    run(ap.parse_args())
