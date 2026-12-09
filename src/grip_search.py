"""Physics-based synthesis of a stable two-chopstick grip, seeded and regularised by the video prior.
CEM over: 6 PCA coefficients of the human grip prior, squeeze, upper-stick anchor/dir, lower-stick anchor/tip offsets."""
import sys, os, json, numpy as np, mujoco, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
import scene

PRIOR = os.path.join(scene.ROOT, "data/prior/grip_prior.npz")
NPC = 6
DIM = NPC + 1 + 6 + 6
_W = {}


def setup():
    m = scene.build().compile(); d = mujoco.MjData(m)
    P = np.load(PRIOR)
    hq = np.array([m.joint(n).qposadr[0] for n in P["names"]])
    hu = np.array([m.actuator(i).id for i in range(m.nu) if m.actuator(i).name.startswith("r_")])
    wq = np.array([m.joint(n).qposadr[0] for n in ["wx", "wy", "wz", "wr1", "wr2", "wr3"]])
    wu = np.array([m.actuator("a_" + n).id for n in ["wx", "wy", "wz", "wr1", "wr2", "wr3"]])
    cs = {n: (m.body(n).id, m.joint(n + "_free").qposadr[0], m.joint(n + "_free").dofadr[0]) for n in ["cs_upper", "cs_lower"]}
    return dict(m=m, d=d, P=P, hq=hq, hu=hu, wq=wq, wu=wu, cs=cs)


def quat_from_z(z):
    z = z / np.linalg.norm(z); x = np.cross([0, 0, 1.0], z)
    if np.linalg.norm(x) < 1e-6: x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x); y = np.cross(z, x); q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).flatten()); return q


FLEX = None


def grip_from_params(W, p):
    """Returns (q_grip, upper (back, tip), lower (back, tip)) in the hand frame at wrist=0."""
    m, d, P = W["m"], W["d"], W["P"]
    c = np.clip(p[:NPC], -2, 2)
    q = np.clip(P["mu"] + (c * P["pc_std"][:NPC]) @ P["pcs"][:NPC], m.jnt_range[W["hq"], 0], m.jnt_range[W["hq"], 1])
    d.qpos[:] = m.qpos0; d.qpos[W["hq"]] = q; mujoco.mj_kinematics(m, d)
    S = lambda n: d.site(n).xpos.copy(); Bp = lambda n: d.body(n).xpos.copy()
    # upper stick: between thumb pad and index/middle distal pads; lower: thumb web -> ring finger tip side
    U0 = 0.5 * (S("r_thumb_tip") + 0.5 * (Bp("r_index_finger_distal") + Bp("r_middle_finger_distal"))) + 0.01 * p[NPC + 1:NPC + 4]
    Ub = np.array([0.045, 0.0, -0.06]) + 0.01 * p[NPC + 4:NPC + 7]        # thumb-index web (collision-free, found by grid scan)
    du = (U0 - Ub) / np.linalg.norm(U0 - Ub)
    u_back = U0 - 0.10 * du; u_tip = u_back + scene.CS_LEN * du
    L0 = np.array([0.055, 0.005, -0.07]) + 0.01 * p[NPC + 7:NPC + 10]     # lower stick rests in the web, below the upper
    l_tip = u_tip + 0.01 * p[NPC + 10:NPC + 13] + np.array([0, 0, -0.006])
    dl = (l_tip - L0) / np.linalg.norm(l_tip - L0)
    l_back = l_tip - scene.CS_LEN * dl
    return q, (u_back, u_tip), (l_back, l_tip)


def place_stick(W, name, back, tip):
    m, d = W["m"], W["d"]; _, qa, da = W["cs"][name]
    d.qpos[qa:qa + 3] = back; d.qpos[qa + 3:qa + 7] = quat_from_z(tip - back); d.qvel[da:da + 6] = 0


def stick_in_hand(W, name):
    """stick back + tip positions expressed in the hand (wrist_r3) frame"""
    d = W["d"]; R = d.body("wrist_r3").xmat.reshape(3, 3); o = d.body("wrist_r3").xpos
    b = W["cs"][name][0]; Rb = d.xmat[b].reshape(3, 3)
    return np.concatenate([(d.xpos[b] - o) @ R, (d.xpos[b] + Rb[:, 2] * scene.CS_LEN - o) @ R])


FLEXMASK = None


def evaluate(p, render=None, wrist_home=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0), return_state=False):
    """close on the sticks -> hold -> 8 wrist rotations -> back home -> open/close index+middle (operability).
    Score: worst slip of either stick in the hand frame, tips meeting when closed and spreading when opened, prior, penetration."""
    W = _W.setdefault("w", None) or _W.update(w=setup()) or _W["w"]
    m, d = W["m"], W["d"]
    mujoco.mj_resetData(m, d)
    q, (ub, ut), (lb, lt) = grip_from_params(W, p)
    names = list(W["P"]["names"])
    flexmask = np.array(["flex" in n or "pip" in n or "dip" in n or n.endswith("_ip") or n.endswith("_mcp") for n in names], float)
    q_open = q - 0.45 * flexmask
    wh = np.array(wrist_home)
    d.qpos[W["wq"]] = wh; d.ctrl[W["wu"]] = wh
    d.qpos[W["hq"]] = q_open; d.ctrl[W["hu"]] = q_open
    mujoco.mj_kinematics(m, d)
    R = d.body("wrist_r3").xmat.reshape(3, 3); o = d.body("wrist_r3").xpos.copy()
    place_stick(W, "cs_upper", o + R @ ub, o + R @ ut); place_stick(W, "cs_lower", o + R @ lb, o + R @ lt)
    mujoco.mj_forward(m, d)
    pen = sum(max(0.0, -d.contact[i].dist) for i in range(d.ncon))
    gc = m.body_gravcomp.copy(); dd = m.dof_damping.copy()
    for n in W["cs"]: m.body_gravcomp[W["cs"][n][0]] = 1.0; da = W["cs"][n][2]; m.dof_damping[da:da + 6] = 0.02
    squeeze = 0.05 + 0.25 / (1 + np.exp(-p[NPC]))
    q_grip = np.clip(q + squeeze * flexmask, m.jnt_range[W["hq"], 0], m.jnt_range[W["hq"], 1])
    frames = []; dt = m.opt.timestep; worst = [0.0]; ref = {}
    def track():
        if ref: worst[0] = max(worst[0], max(np.linalg.norm(stick_in_hand(W, n) - ref[n]) for n in W["cs"]))
    def run(T, ctrl_fn, check=True):
        for k in range(int(T / dt)):
            ctrl_fn(k * dt); mujoco.mj_step(m, d)
            if render is not None and k % 20 == 0: frames.append(render(d))
            if check and k % 10 == 0: track()
            if not np.isfinite(d.qpos).all(): return False
        return True
    ok = run(0.4, lambda t: d.ctrl.__setitem__(W["hu"], q_open + (q_grip - q_open) * min(1, t / 0.3)), check=False)
    m.body_gravcomp[:] = gc; m.dof_damping[:] = dd
    ok = ok and run(0.6, lambda t: None, check=False)
    ref.update({n: stick_in_hand(W, n) for n in W["cs"]})
    state = dict(q_hand=d.qpos[W["hq"]].copy(), ctrl_hand=d.ctrl[W["hu"]].copy())
    Rh = d.body("wrist_r3").xmat.reshape(3, 3); oh = d.body("wrist_r3").xpos.copy()
    for n in W["cs"]:
        b = W["cs"][n][0]; state[n + "_pos"] = (d.xpos[b] - oh) @ Rh; state[n + "_mat"] = Rh.T @ d.xmat[b].reshape(3, 3)
    tipd_closed = np.linalg.norm(d.site("cs_upper_tip").xpos - d.site("cs_lower_tip").xpos)
    rots = [(0.7, 0, 0), (0, 0.7, 0), (0, 0, 0.7), (-0.7, 0, 0), (0, -0.7, 0), (0, 0, -0.7), (0.5, 0.5, 0), (0, -0.5, 0.5)]
    cur = wh.copy()
    for r in rots:
        tgt = wh + np.r_[0, 0, 0, r]; st = cur.copy()
        ok = ok and run(0.3, lambda t, tgt=tgt, st=st: d.ctrl.__setitem__(W["wu"], st + (tgt - st) * min(1, t / 0.2)))
        cur = tgt
        if not ok: break
    st = cur.copy()
    ok = ok and run(0.5, lambda t: d.ctrl.__setitem__(W["wu"], st + (wh - st) * min(1, t / 0.3)))
    # operability: open index+middle (moves the upper stick), then close again; lower stick should stay put
    opn = np.zeros(20)
    for i, n in enumerate(names):
        if ("index" in n or "middle" in n) and ("mcp_flex" in n or "pip" in n): opn[i] = -0.35
    base_ctrl = d.ctrl[W["hu"]].copy()
    ok = ok and run(0.4, lambda t: d.ctrl.__setitem__(W["hu"], base_ctrl + opn * min(1, t / 0.25)))
    tipd_open = np.linalg.norm(d.site("cs_upper_tip").xpos - d.site("cs_lower_tip").xpos) if ok else 0
    ok = ok and run(0.4, lambda t: d.ctrl.__setitem__(W["hu"], base_ctrl + opn * max(0, 1 - t / 0.25)))
    if not ok: return dict(score=-1e3)
    tipd_end = np.linalg.norm(d.site("cs_upper_tip").xpos - d.site("cs_lower_tip").xpos)
    held = worst[0] < 0.015
    prior = float(np.sum(np.clip(p[:NPC], -2, 2) ** 2))
    lower_slip = np.linalg.norm(stick_in_hand(W, "cs_lower") - ref["cs_lower"])
    score = (-60 * worst[0] - 40 * lower_slip - 40 * abs(tipd_closed - 0.003) - 40 * abs(tipd_end - 0.003)
             + 25 * min(tipd_open, 0.03) - 0.2 * prior - 200 * pen - 0.02 * float(np.sum(p[NPC + 1:] ** 2)))
    out = dict(score=score, worst=worst[0], lower_slip=lower_slip, tipd_closed=tipd_closed, tipd_open=tipd_open, tipd_end=tipd_end,
               held=held, prior=prior, pen=pen, squeeze=squeeze)
    if render is not None: out["frames"] = frames
    if return_state: out["state"] = state
    return out


def cem(iters=40, pop=140, elite=14, seed=0):
    rng = np.random.default_rng(seed); mu = np.zeros(DIM); sd = np.r_[np.full(NPC, 0.8), 1.0, np.full(12, 0.8)]
    best = (-1e9, None, None); log = []
    with mp.Pool(14) as pool:
        for it in range(iters):
            X = mu + sd * rng.standard_normal((pop, DIM)); X[0] = mu
            R = pool.map(evaluate, list(X))
            S = np.array([r["score"] for r in R]); idx = np.argsort(-S)[:elite]
            mu = X[idx].mean(0); sd = np.maximum(X[idx].std(0), 0.05)
            if S[idx[0]] > best[0]: best = (S[idx[0]], X[idx[0]].copy(), R[idx[0]])
            log.append(dict(it=it, best=float(S[idx[0]]), mean_elite=float(S[idx].mean()), held_frac=float(np.mean([r.get("held", False) for r in R]))))
            b = best[2]
            print(f"it {it:2d} best {best[0]:7.3f} worst-slip {b.get('worst', 0) * 1e3:5.1f}mm lower-slip {b.get('lower_slip', 0) * 1e3:5.1f}mm "
                  f"tips closed/open/end {b.get('tipd_closed', 0) * 1e3:4.1f}/{b.get('tipd_open', 0) * 1e3:4.1f}/{b.get('tipd_end', 0) * 1e3:4.1f}mm "
                  f"prior {b.get('prior', 0):.2f} pen {b.get('pen', 0) * 1e3:.1f}mm pop-held {log[-1]['held_frac']:.2f}", flush=True)
    return best, log


if __name__ == "__main__":
    out = os.path.join(scene.ROOT, "data/prior/grip.npz")
    (s, p, r), log = cem()
    np.savez(out, params=p, score=s, log=json.dumps(log), info=json.dumps({k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in r.items()}))
    print("saved", out, r)
