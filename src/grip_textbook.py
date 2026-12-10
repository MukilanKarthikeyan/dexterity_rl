"""Ablation grip: the textbook ("video") chopstick hold, as in common robot demos and instructional material.

  lower stick: seated in the thumb-index web and resting on the ring finger's distal pad; meant to stay still
  upper stick: held like a pen by the thumb pad, index distal pad and the side of the middle finger; it alone opens and closes
  both sticks run along the fingers (not across the palm, as the video-prior grip in grip_search.py does), held about
  a quarter to a third of the way from the back, so the tips reach well past the fingertips.

CEM over 20 joint offsets around a hand-designed pen-grip pose, plus stick anchor offsets and the back overhang.  Each candidate
is closed on the sticks, held, shaken through 8 wrist rotations, then opened and closed with index+middle only.
Score: worst slip of either stick in the hand frame, the lower stick's motion while opening (must stay put), tip opening
15-25 mm, tips meeting when closed, both sticks within ~30 deg of the finger axis, lower tip at least 5 cm past the index/middle fingertips, no penetration.
No video-pose prior here on purpose: the Commons clips show an unusual grip.  This file does not fix any joint; the env's
hand="fixed" mode is what holds the fingers for the fixed-finger ablation arm.

Writes data/prior/grip_textbook.npz (params, score, log, info) and data/prior/grip_textbook_state.npz (settled state, as env loads it).
"""
import sys, os, json, numpy as np, mujoco, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
import scene, grip_search as gs

NJ = 20
DIM = NJ + 3 + 3 + 3 + 3 + 1 + 1          # joints, lower web anchor, lower ring anchor, upper pinch anchor, upper tip offset, overhang, squeeze
_W = {}
# hand frame: fingers along -z, curl toward +y, thumb at +x.  Pen-grip pose (Wuji joint names as in grip_prior).
Q0 = dict(r_thumb_cmc_flex=0.75, r_thumb_cmc_abd=-0.25, r_thumb_mcp=0.25, r_thumb_ip=0.3,
          r_index_finger_mcp_flex=0.45, r_index_finger_mcp_abd=0.0, r_index_finger_pip=0.55, r_index_finger_dip=0.3,
          r_middle_finger_mcp_flex=0.5, r_middle_finger_mcp_abd=0.0, r_middle_finger_pip=0.7, r_middle_finger_dip=0.3,
          r_ring_finger_mcp_flex=0.35, r_ring_finger_mcp_abd=0.0, r_ring_finger_pip=0.55, r_ring_finger_dip=0.3,
          r_pinky_mcp_flex=0.8, r_pinky_mcp_abd=0.0, r_pinky_pip=1.0, r_pinky_dip=0.4)
OPEN_JOINTS = ("index_finger_mcp_flex", "index_finger_pip", "middle_finger_mcp_flex", "middle_finger_pip")


def W_():
    if "w" not in _W:
        W = gs.setup(); W["names"] = list(W["P"]["names"]); W["q0"] = np.array([Q0[n] for n in W["names"]]); _W["w"] = W
    return _W["w"]


def open_vector(names, amount=0.35):
    """Finger-control direction that opens the upper stick: extend index and middle (MCP flex + PIP)."""
    return np.array([-amount if any(j in n for j in OPEN_JOINTS) else 0.0 for n in names])


def grip_from_params(W, p):
    m, d = W["m"], W["d"]
    q = np.clip(W["q0"] + 0.25 * p[:NJ], m.jnt_range[W["hq"], 0], m.jnt_range[W["hq"], 1])
    d.qpos[:] = m.qpos0; d.qpos[W["hq"]] = q; mujoco.mj_kinematics(m, d)
    R = d.body("wrist_r3").xmat.reshape(3, 3); o = d.body("wrist_r3").xpos
    H = lambda x: (x - o) @ R; B = lambda n: H(d.body(n).xpos); S = lambda n: H(d.site(n).xpos)
    k = NJ
    web = 0.5 * (B("r_thumb_middle") + B("r_index_finger_proximal")) + np.array([0, 0.012, 0]) + 0.01 * p[k:k + 3]; k += 3
    ring = 0.65 * B("r_ring_finger_distal") + 0.35 * B("r_middle_finger_distal") + np.array([0.0, 0.010, 0]) + 0.01 * p[k:k + 3]; k += 3
    pinch = (S("r_thumb_tip") + B("r_index_finger_distal") + B("r_middle_finger_distal")) / 3 + np.array([0, 0.004, 0]) + 0.01 * p[k:k + 3]; k += 3
    dl = (ring - web) / np.linalg.norm(ring - web)
    overhang = 0.035 + 0.015 * np.tanh(p[NJ + 12])                      # 2-5 cm behind the web: the Wuji fingers are ~12 cm past the web (human ~8-9 cm)
    l_back = web - overhang * dl; l_tip = l_back + scene.CS_LEN * dl
    u_tip = l_tip + np.array([0, -0.004, 0]) + 0.005 * p[k:k + 3]        # tips meet, upper on the back-of-hand side
    du = (u_tip - pinch) / np.linalg.norm(u_tip - pinch)
    u_back = u_tip - scene.CS_LEN * du
    return q, (u_back, u_tip), (l_back, l_tip)


def squeeze_delta(W, depth):
    """Joint-space squeeze: for each TOUCH pair, move the finger's closest point `depth` metres into its stick (damped
    least squares on that finger body's point Jacobian, hand joints only).  A uniform curl of every flex joint, as
    grip_search.py does for the palm-crossing grip, swings the thumb away from a pen-held stick."""
    m, d = W["m"], W["d"]
    if "hv" not in W: W["hv"] = np.array([m.joint(n).dofadr[0] for n in W["names"]])
    _geom_tables()            # must not touch d: the caller has just posed the hand and sticks
    ft = np.zeros(6); rows = []; tg = []; jp = np.zeros((3, m.nv))
    for a, b in TOUCH:
        best = min(((mujoco.mj_geomDistance(m, d, ga, gb, 0.05, ft), ft.copy()) for ga in W["geoms"][a] for gb in W["geoms"][b]), key=lambda x: x[0])
        pf, ps = best[1][:3], best[1][3:]; n = (ps - pf) * (1.0 if best[0] >= 0 else -1.0)   # fromto reverses when the geoms overlap
        if np.linalg.norm(n) < 1e-6: n = ps - d.body(a).xpos            # touching exactly: push toward the stick from the body origin
        n = n / (np.linalg.norm(n) + 1e-9)
        mujoco.mj_jac(m, d, jp, None, pf, m.body(a).id); rows.append(jp[:, W["hv"]].copy()); tg.append(n * depth)
    # one stacked damped least-squares solve: every contact moves `depth` straight into its stick (per-finger solves fight
    # through the shared thumb/index joints; a 1-D-per-contact solve is near singular and swings the fingers sideways)
    A = np.vstack(rows); b = np.concatenate(tg)
    return np.linalg.solve(A.T @ A + 2e-4 * np.eye(A.shape[1]), A.T @ b)


WRIST_HOME = (0.0, 0.0, 0.60, -1.5708, -1.3963, 0.0)   # thumb up, palm facing sideways, fingers forward 10 deg below horizontal: the human textbook hold; high enough that the sticks clear the table during the search


def evaluate(p, render=None, wrist_home=WRIST_HOME, return_state=False):
    W = _geom_tables(); m, d = W["m"], W["d"]; names = W["names"]
    mujoco.mj_resetData(m, d)
    q, (ub, ut), (lb, lt) = grip_from_params(W, p)
    flexmask = np.array([("flex" in n or "pip" in n or "dip" in n or n.endswith("_ip") or n.endswith("_mcp")) for n in names], float)
    q_open = q.copy()      # start at the grip pose: pre-opening with flexmask swings the thumb through the upper stick
    wh = np.array(wrist_home); d.qpos[W["wq"]] = wh; d.ctrl[W["wu"]] = wh
    d.qpos[W["hq"]] = q_open; d.ctrl[W["hu"]] = q_open; mujoco.mj_kinematics(m, d)
    R = d.body("wrist_r3").xmat.reshape(3, 3); o = d.body("wrist_r3").xpos.copy()
    gs.place_stick(W, "cs_upper", o + R @ ub, o + R @ ut); gs.place_stick(W, "cs_lower", o + R @ lb, o + R @ lt)
    mujoco.mj_forward(m, d)
    pen = sum(max(0.0, -d.contact[i].dist) for i in range(d.ncon))
    gc = m.body_gravcomp.copy(); dd = m.dof_damping.copy()
    BIG = np.array([60.0, 60.0, 60.0, 1.5, 1.5, 1.5])      # sticks held nearly still while the fingers close and pre-load on them
    def stick_damp(f):
        for n in W["cs"]: da = W["cs"][n][2]; m.dof_damping[da:da + 6] = dd[da:da + 6] + f * BIG
    for n in W["cs"]: m.body_gravcomp[W["cs"][n][0]] = 1.0
    stick_damp(1.0)
    squeeze = 0.003 + 0.012 / (1 + np.exp(-p[NJ + 13]))                # 3-15 mm into the sticks (position control: this sets the grip force)
    q_grip = np.clip(q + squeeze_delta(W, squeeze), m.jnt_range[W["hq"], 0], m.jnt_range[W["hq"], 1])
    frames = []; dt = m.opt.timestep; worst = [0.0]; ref = {}

    th = set(W["geoms"]["r_thumb_distal"]); up = set(W["geoms"]["cs_upper"]); thumb_on = [0, 0]

    def track():
        if ref:
            worst[0] = max(worst[0], max(np.linalg.norm(gs.stick_in_hand(W, n) - ref[n]) for n in W["cs"]))
            thumb_on[0] += any((c.geom1 in th and c.geom2 in up) or (c.geom2 in th and c.geom1 in up) for c in d.contact[:d.ncon]); thumb_on[1] += 1

    def run(T, fn, check=True):
        for k in range(int(T / dt)):
            fn(k * dt); mujoco.mj_step(m, d)
            if render is not None and k % 20 == 0: frames.append(render(d))
            if check and k % 10 == 0: track()
            if not np.isfinite(d.qpos).all(): return False
        return True
    ok = run(0.3, lambda t: d.ctrl.__setitem__(W["hu"], q_open + (q_grip - q_open) * min(1, t / 0.25)), check=False)
    lo_, hi_ = m.jnt_range[W["hq"], 0], m.jnt_range[W["hq"], 1]

    def closed_loop(t):        # grasp controller: every 50 ms aim each contact finger `squeeze` into its stick from where it is now; gravity ramps in
        f = float(np.clip(1.0 - (t - 0.3) / 0.4, 0.0, 1.0))      # 0.3 s settle against still sticks, then damping + gravity comp ramp off over 0.4 s
        stick_damp(f)
        for n in W["cs"]: m.body_gravcomp[W["cs"][n][0]] = f
        if int(round(t / dt)) % 25 == 0: d.ctrl[W["hu"]] = np.clip(d.qpos[W["hq"]] + squeeze_delta(W, squeeze), lo_, hi_)
    ok = ok and run(0.9, closed_loop, check=False)
    m.body_gravcomp[:] = gc; m.dof_damping[:] = dd
    ok = ok and run(0.3, lambda t: None, check=False)      # targets frozen from here on: this ctrl is what the env will hold
    ref.update({n: gs.stick_in_hand(W, n) for n in W["cs"]})
    state = dict(q_hand=d.qpos[W["hq"]].copy(), ctrl_hand=d.ctrl[W["hu"]].copy())
    Rh = d.body("wrist_r3").xmat.reshape(3, 3); oh = d.body("wrist_r3").xpos.copy()
    for n in W["cs"]:
        b = W["cs"][n][0]; state[n + "_pos"] = (d.xpos[b] - oh) @ Rh; state[n + "_mat"] = Rh.T @ d.xmat[b].reshape(3, 3)
    tipd_closed = np.linalg.norm(d.site("cs_upper_tip").xpos - d.site("cs_lower_tip").xpos)
    tip_reach = -(Rh.T @ (d.site("cs_lower_tip").xpos - oh))[2] - max(-(Rh.T @ (d.site(s).xpos - oh))[2] for s in ("r_index_finger_tip", "r_middle_finger_tip"))
    ang = [float(np.degrees(np.arccos(np.clip(-(Rh.T @ d.xmat[W["cs"][n][0]].reshape(3, 3))[2, 2], -1, 1)))) for n in W["cs"]]
    cur = wh.copy()
    for r in [(0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (-0.5, 0, 0), (0, -0.5, 0), (0, 0, -0.5), (0.35, 0.35, 0), (0, -0.35, 0.35)]:   # the env's wrist range (+-0.5 rad)
        tgt = wh + np.r_[0, 0, 0, r]; st = cur.copy()
        ok = ok and run(0.35, lambda t, tgt=tgt, st=st: d.ctrl.__setitem__(W["wu"], st + (tgt - st) * min(1, t / 0.25))); cur = tgt
        if not ok: break
    st = cur.copy()
    ok = ok and run(0.5, lambda t: d.ctrl.__setitem__(W["wu"], st + (wh - st) * min(1, t / 0.3)))
    if not ok: return dict(score=-1e3)
    opn = open_vector(names)
    base = d.ctrl[W["hu"]].copy(); lo_before = gs.stick_in_hand(W, "cs_lower").copy()
    tipd = lambda: float(np.linalg.norm(d.site("cs_upper_tip").xpos - d.site("cs_lower_tip").xpos))
    gaps, lower_move = {}, 0.0
    for sgn in (1.0, -1.0):   # the env's synergy spans a in [-1, 1]: drive it both ways and keep the closest and widest tip gaps
        ok = ok and run(0.4, lambda t: d.ctrl.__setitem__(W["hu"], base + sgn * opn * min(1, t / 0.25)))
        if not ok: return dict(score=-1e3)
        gaps[sgn] = tipd(); lower_move = max(lower_move, float(np.linalg.norm(gs.stick_in_hand(W, "cs_lower") - lo_before)))
        ok = run(0.4, lambda t: d.ctrl.__setitem__(W["hu"], base + sgn * opn * max(0, 1 - t / 0.25)))
        if not ok: return dict(score=-1e3)
    tipd_end = tipd(); tipd_min = min(tipd_closed, *gaps.values()); tipd_max = max(tipd_closed, *gaps.values())
    tipd_open = tipd_max
    lower_slip = np.linalg.norm(gs.stick_in_hand(W, "cs_lower") - ref["cs_lower"])
    score = (-60 * worst[0] - 40 * lower_slip - 120 * lower_move - 150 * max(0.0, tipd_min - 0.003) - 20 * abs(tipd_end - tipd_closed)
             + 60 * min(tipd_max, 0.025) + 10 * thumb_on[0] / max(1, thumb_on[1]) - 0.2 * sum(max(0, a - 30) for a in ang) - 100 * max(0.0, 0.05 - tip_reach) - 200 * pen - 0.01 * float(np.sum(p ** 2)))
    out = dict(score=score, worst=worst[0], lower_slip=lower_slip, lower_move=lower_move, tipd_closed=tipd_closed, tipd_open=tipd_open,
               tipd_end=tipd_end, tipd_min=tipd_min, synergy_sign_closes=float(np.sign(gaps[-1.0] - gaps[1.0])), ang_upper=ang[0], ang_lower=ang[1], tip_reach=tip_reach, pen=pen, squeeze=squeeze, thumb_on_upper=thumb_on[0] / max(1, thumb_on[1]), held=worst[0] < 0.015)
    if render is not None: out["frames"] = frames
    if return_state: out["state"] = state
    return out


# contacts the textbook hold needs (body pairs): upper pinched between thumb pad and index pad, resting on the middle finger's side;
# lower seated against the thumb base / web and resting on the ring finger.
TOUCH = [("r_thumb_distal", "cs_upper"), ("r_index_finger_distal", "cs_upper"), ("r_middle_finger_distal", "cs_upper"),
         ("r_ring_finger_distal", "cs_lower"), ("r_thumb_middle", "cs_lower"), ("r_index_finger_proximal", "cs_lower")]   # lower clamped in the web between thumb base and index base


def _coll_geoms(m, body):
    b = m.body(body).id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


def _geom_tables():
    W = W_(); m = W["m"]
    if "geoms" not in W:
        W["geoms"] = {n: _coll_geoms(m, n) for pr in TOUCH for n in pr}
        W["hand_geoms"] = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("r_") and (m.geom_contype[g] or m.geom_conaffinity[g])]
        W["cs_geoms"] = {n: _coll_geoms(m, n) for n in ("cs_upper", "cs_lower")}
    return W


def geo_loss(p, detail=False):
    """Kinematics only (no simulation): required finger-stick pairs touching, nothing penetrating, prior toward Q0."""
    W = _geom_tables(); m, d = W["m"], W["d"]
    q, (ub, ut), (lb, lt) = grip_from_params(W, p)
    R = d.body("wrist_r3").xmat.reshape(3, 3); o = d.body("wrist_r3").xpos.copy()
    gs.place_stick(W, "cs_upper", o + R @ ub, o + R @ ut); gs.place_stick(W, "cs_lower", o + R @ lb, o + R @ lt)
    mujoco.mj_kinematics(m, d)
    ft = np.zeros(6)
    gd = lambda a, b: min(mujoco.mj_geomDistance(m, d, ga, gb, 0.05, ft) for ga in W["geoms"][a] for gb in W["geoms"][b]) if W["geoms"][a] and W["geoms"][b] else 0.05
    touch = np.array([gd(a, b) for a, b in TOUCH])
    pen = 0.0
    for s in ("cs_upper", "cs_lower"):
        for gb in W["cs_geoms"][s]:
            for ga in W["hand_geoms"]:
                pen += max(0.0, -mujoco.mj_geomDistance(m, d, ga, gb, 0.01, ft))
    cross = min(mujoco.mj_geomDistance(m, d, a, b, 0.05, ft) for a in W["cs_geoms"]["cs_upper"] for b in W["cs_geoms"]["cs_lower"])

    def side(fb):             # unit vector from the upper stick to finger body fb's nearest point
        dist, f = min(((mujoco.mj_geomDistance(m, d, ga, gb, 0.05, ft), ft.copy()) for ga in W["geoms"][fb] for gb in W["geoms"]["cs_upper"]), key=lambda x: x[0])
        v = (f[:3] - f[3:]) * (1.0 if dist >= 0 else -1.0); return v / (np.linalg.norm(v) + 1e-9)
    oppose = float(side("r_thumb_distal") @ side("r_index_finger_distal"))     # a pinch: thumb pad and index pad on opposite sides (-1)
    loss = 1e3 * np.sum(np.maximum(touch, 0) ** 2) * 10 + 1e3 * np.sum(np.maximum(-touch - 0.001, 0) ** 2) * 10 + 50 * pen + 200 * max(0, 0.0005 - cross) + 0.5 * max(0.0, oppose + 0.6) ** 2 + 0.002 * np.sum(p[:NJ] ** 2)
    return (loss, dict(touch_mm=np.round(touch * 1e3, 1).tolist(), pen_mm=round(pen * 1e3, 2), cross_mm=round(cross * 1e3, 1), oppose=round(oppose, 2))) if detail else loss


def geo_seed(iters=120, pop=200, elite=20, seed=0):
    rng = np.random.default_rng(seed); mu = np.zeros(DIM); sd = np.r_[np.full(NJ, 1.0), np.full(12, 1.0), 1.0, 0.3]
    best = (1e9, None)
    for it in range(iters):
        X = mu + sd * rng.standard_normal((pop, DIM)); X[0] = mu
        L = np.array([geo_loss(x) for x in X]); idx = np.argsort(L)[:elite]
        mu = X[idx].mean(0); sd = np.maximum(X[idx].std(0), 0.02)
        if L[idx[0]] < best[0]: best = (L[idx[0]], X[idx[0]].copy())
        if it % 20 == 0 or it == iters - 1: print(f"geo it {it:3d} loss {best[0]:.4f}", geo_loss(best[1], True)[1], flush=True)
    return best[1]


def cem(iters=40, pop=84, elite=10, seed=0, procs=6, mu0=None):
    rng = np.random.default_rng(seed); mu = np.zeros(DIM) if mu0 is None else mu0.copy(); sd = np.r_[np.full(NJ, 0.8), np.full(12, 0.8), 1.0, 1.0] * (1.0 if mu0 is None else 0.3)
    best = (-1e9, None, None); log = []
    with mp.Pool(procs) as pool:
        for it in range(iters):
            X = mu + sd * rng.standard_normal((pop, DIM)); X[0] = mu
            R = pool.map(evaluate, list(X))
            S = np.array([r["score"] for r in R]); idx = np.argsort(-S)[:elite]
            mu = X[idx].mean(0); sd = np.maximum(X[idx].std(0), 0.05)
            if S[idx[0]] > best[0]: best = (S[idx[0]], X[idx[0]].copy(), R[idx[0]])
            b = best[2]; log.append(dict(it=it, best=float(best[0]), mean_elite=float(S[idx].mean()), held_frac=float(np.mean([r.get("held", False) for r in R]))))
            print(f"it {it:2d} best {best[0]:7.3f} slip {b.get('worst', 0) * 1e3:5.1f}mm lower-move {b.get('lower_move', 0) * 1e3:4.1f}mm "
                  f"tips closed/min/max/end {b.get('tipd_closed', 0) * 1e3:4.1f}/{b.get('tipd_min', 0) * 1e3:4.1f}/{b.get('tipd_open', 0) * 1e3:4.1f}/{b.get('tipd_end', 0) * 1e3:4.1f}mm "
                  f"reach {b.get('tip_reach', 0) * 1e3:3.0f}mm angle up/lo {b.get('ang_upper', 0):3.0f}/{b.get('ang_lower', 0):3.0f}deg pen {b.get('pen', 0) * 1e3:.1f}mm thumb-on {b.get('thumb_on_upper', 0):.2f} pop-held {log[-1]['held_frac']:.2f}", flush=True)
    return best, log


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=40); ap.add_argument("--pop", type=int, default=84)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--probe", action="store_true"); ap.add_argument("--geo_iters", type=int, default=120)
    ap.add_argument("--init", default="", help="warm start: an earlier grip_textbook.npz")
    a = ap.parse_args()
    mu0 = np.load(a.init)["params"] if a.init else (geo_seed(a.geo_iters) if a.geo_iters > 0 else None)
    if mu0 is not None and not a.init: np.save(os.path.join(scene.ROOT, "data/prior/grip_textbook_geo.npy"), mu0)
    if a.probe:      # score the starting pose (geometric seed, or the hand-designed pose with --geo_iters 0) only
        r = evaluate(np.zeros(DIM) if mu0 is None else mu0); print({k: (round(float(v), 4) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in r.items()}); sys.exit()
    (s, p, r), log = cem(a.iters, a.pop, procs=a.procs, mu0=mu0)
    info = {k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in r.items()}
    np.savez(os.path.join(scene.ROOT, "data/prior/grip_textbook.npz"), params=p, score=s, log=json.dumps(log), info=json.dumps(info), wrist_home=np.array(WRIST_HOME))
    st = evaluate(p, return_state=True)["state"]; np.savez(os.path.join(scene.ROOT, "data/prior/grip_textbook_state.npz"), **st)
    print("saved", info)
