"""Chopstick pick-up stage: the hand starts open, the chopsticks start loose (ultimately lying on the table), and the hand must
pick them up and settle them into the grip the chopstick policy uses (env.settled_grip).

Reverse curriculum (we know the goal state exactly, so start next to it and move the start away as the policy improves):
  level 0  both sticks in the grip, knocked loose: slid <= 2 cm along their axis, <= 4 mm sideways, <= 8 deg
  level 1  bigger: <= 3 cm along, <= 8 mm sideways, <= 15 deg, fingers slightly relaxed
  level 2  lower stick in the hand (displaced as level 0), upper stick lying on the table in front of the hand
  level 3  both sticks lying on the table, roughly parallel, hand open above them
Episodes start at the current level 70% of the time and at an easier level otherwise (no forgetting).

Success: both sticks within SUCC_ERR of their grip pose in the hand frame (mean of back- and tip-point error; the two sticks may
swap roles), neither touching the table, held for 1 s.  Same hand, wrist and finger action mapping as ChopstickEnv(hand="open"),
with a wider finger range (2.5 prior sd) and wrist range (it must reach the table).
"""
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(__file__))
import scene, env as E, grip_search as gs

SUCC_ERR = 0.008
HOLD = 25
EP_LEN = {0: 150, 1: 200, 2: 300, 3: 300}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class PickupEnv(E.ChopstickEnv):
    def __init__(self, seed=0, render=False, img=64, grip="current", **_):
        self.level = 0
        super().__init__(seed=seed, render=render, img=img, grip=grip, hand="open")
        m = self.m
        self.W = dict(m=m, d=self.d, cs={n: v[:3] for n, v in self.cs.items()})
        self.geom_finger = np.full(m.ngeom, -1)
        for g in self.hand_geoms:
            n = m.body(m.geom_bodyid[g]).name
            self.geom_finger[g] = next((i for i, f in enumerate(FINGERS) if f in n), 5)   # 5 = palm / wrist
        self.cs_geom = {self.cs[n][3]: n for n in self.cs}
        flex = np.array([("flex" in n or "pip" in n or "dip" in n or n.endswith("_ip") or n.endswith("_mcp")) for n in self.names], float)
        lo, hi = m.actuator_ctrlrange[self.hu, 0], m.actuator_ctrlrange[self.hu, 1]
        self.open_ctrl = np.clip(self.G["ctrl_hand"] - 0.5 * flex, lo, hi)
        self.tgt = {n: (self.G[n + "_pos"], self.G[n + "_pos"] + self.G[n + "_mat"][:, 2] * scene.CS_LEN) for n in self.cs}
        self.obs_dim = len(self._obs(dummy=True))

    # ---------------- geometry
    def stick_ends_hand(self, n):
        R, o = self.hand_frame(); b = self.cs[n][0]; back = self.d.xpos[b]; tip = back + self.d.xmat[b].reshape(3, 3)[:, 2] * scene.CS_LEN
        return (back - o) @ R, (tip - o) @ R

    def errors(self):
        """Per-stick grip error (m), with the better of the two stick-to-slot assignments (the sticks are identical)."""
        ends = {n: self.stick_ends_hand(n) for n in self.cs}
        e = lambda n, slot: 0.5 * (np.linalg.norm(ends[n][0] - self.tgt[slot][0]) + np.linalg.norm(ends[n][1] - self.tgt[slot][1]))
        a = np.array([e("cs_upper", "cs_upper"), e("cs_lower", "cs_lower")]); b = np.array([e("cs_upper", "cs_lower"), e("cs_lower", "cs_upper")])
        return (a, False) if a.sum() <= b.sum() else (b, True)

    def contacts(self):
        """per stick: touches table, and which of thumb/index/middle/ring/pinky/palm touch it"""
        out = {n: [0.0, np.zeros(6)] for n in self.cs}
        for c in self.d.contact[:self.d.ncon]:
            for g, h in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self.cs_geom:
                    n = self.cs_geom[g]
                    if h == self.table: out[n][0] = 1.0
                    elif self.geom_finger[h] >= 0: out[n][1][self.geom_finger[h]] = 1.0
        return out

    # ---------------- reset
    def _place_from_grip(self, n, along, side, ang):
        R, o = self.hand_frame(); back, tip = self.tgt[n]; ax = (tip - back) / np.linalg.norm(tip - back)
        perp = np.cross(ax, self.rng.normal(size=3)); perp /= np.linalg.norm(perp)
        rot = np.cross(ax, self.rng.normal(size=3)); rot /= np.linalg.norm(rot)
        th = self.rng.uniform(-ang, ang); ax2 = np.cos(th) * ax + np.sin(th) * rot
        c = 0.5 * (back + tip) + self.rng.uniform(-along, along) * ax + self.rng.uniform(0, side) * perp
        gs.place_stick(self.W, n, o + R @ (c - 0.5 * scene.CS_LEN * ax2), o + R @ (c + 0.5 * scene.CS_LEN * ax2))

    def _place_on_table(self, names):
        R, o = self.hand_frame(); r = self.rng
        fwd = R @ np.array([0, 0, -1.0]); fwd[2] = 0; fwd /= np.linalg.norm(fwd) + 1e-9      # finger direction, flattened
        yaw = r.uniform(-0.5, 0.5); c, s = np.cos(yaw), np.sin(yaw); ax = np.array([c * fwd[0] - s * fwd[1], s * fwd[0] + c * fwd[1], 0.0])
        side = np.array([-ax[1], ax[0], 0.0])
        mid = o.copy(); mid[:2] += 0.06 * fwd[:2] + r.uniform(-0.03, 0.03, 2); sep = r.uniform(0.012, 0.03)
        for k, n in enumerate(names):
            ctr = mid + (k - 0.5 * (len(names) - 1)) * sep * side + r.uniform(-0.01, 0.01) * ax
            ctr[2] = scene.TABLE_Z + scene.CS_R_BACK + 0.001
            a2 = ax + r.normal(0, 0.05, 3) * np.array([1, 1, 0]); a2 /= np.linalg.norm(a2)
            gs.place_stick(self.W, n, ctr - 0.5 * scene.CS_LEN * a2, ctr + 0.5 * scene.CS_LEN * a2)

    def reset(self):
        m, d, G, r = self.m, self.d, self.G, self.rng
        lvl = self.level if r.uniform() < 0.7 or self.level == 0 else int(r.integers(0, self.level))
        mujoco.mj_resetData(m, d)
        wh = self.wrist_home + r.uniform([-0.03, -0.03, -0.01, -0.1, -0.1, -0.1], [0.03, 0.03, 0.02, 0.1, 0.1, 0.1])
        d.qpos[self.wq] = wh; d.ctrl[self.wu] = wh
        hand = G["ctrl_hand"] if lvl <= 2 else self.open_ctrl
        if lvl == 1: hand = G["ctrl_hand"] + r.uniform(0, 0.25) * (self.open_ctrl - G["ctrl_hand"])     # slightly relaxed
        d.qpos[self.hq] = G["q_hand"] if lvl <= 2 else hand; d.ctrl[self.hu] = hand
        mujoco.mj_kinematics(m, d)
        for b, qa, da, g in self.objs.values():          # no object in this stage
            d.qpos[qa:qa + 7] = [3, 3, 0.5, 1, 0, 0, 0]; m.body_gravcomp[b] = 1.0
        self.obj = "cube"; self.obj_size = np.zeros(3); self.obj_rest = 0.0
        if lvl == 0:
            for n in self.cs: self._place_from_grip(n, 0.02, 0.004, np.radians(8))
        elif lvl == 1:
            for n in self.cs: self._place_from_grip(n, 0.03, 0.008, np.radians(15))
        elif lvl == 2:
            self._place_from_grip("cs_lower", 0.01, 0.003, np.radians(5)); self._place_on_table(["cs_upper"])
        else:
            self._place_on_table(["cs_upper", "cs_lower"])
        if lvl >= 2:     # raise the hand a little above sticks lying on the table
            d.qpos[self.wq[2]] += 0.03; d.ctrl[self.wu[2]] += 0.03
        for n in self.cs: m.geom_friction[self.cs[n][3], 0] = r.uniform(0.5, 0.9)
        mujoco.mj_forward(m, d)
        for _ in range(int(0.1 / m.opt.timestep)): mujoco.mj_step(m, d)
        self.wrist_tgt = d.ctrl[self.wu].copy(); self.prev_a = np.zeros(self.act_dim)
        self.nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.t = 0; self.hold = 0; self.lvl = lvl; self.best_err = 1.0
        self.ep = dict(ret=0.0, lift=0.0)
        return self._obs()

    # ---------------- step
    def step(self, a):
        m, d = self.m, self.d; a = np.clip(a, -1, 1)
        self.wrist_tgt[:3] += 0.008 * a[:3]; self.wrist_tgt[3:] += 0.04 * a[3:6]
        lo = self.wrist_home + np.array([-0.15, -0.15, -0.25, -1.0, -1.0, -1.0]); hi = self.wrist_home + np.array([0.15, 0.15, 0.12, 1.0, 1.0, 1.0])
        self.wrist_tgt = np.clip(self.wrist_tgt, lo, hi); d.ctrl[self.wu] = self.wrist_tgt
        qf = self.G["ctrl_hand"] + 2.5 * self.prior_sd * a[6:]
        d.ctrl[self.hu] = np.clip(qf, m.actuator_ctrlrange[self.hu, 0], m.actuator_ctrlrange[self.hu, 1])
        for _ in range(self.n_sub): mujoco.mj_step(m, d)
        self.t += 1
        nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        R, o = self.hand_frame()
        far = any(np.linalg.norm(d.xpos[self.cs[n][0]] - o) > 0.45 for n in self.cs)
        if nbad > self.nbad or not np.isfinite(d.qpos).all() or far:
            self.nbad = nbad
            return np.nan_to_num(self._obs()), (-5.0 if far else 0.0), True, self._info(success=0.0, unstable=float(not far), timeout=0.0)
        err, _ = self.errors(); con = self.contacts()
        on_table = [con[n][0] for n in self.cs]; touched = [con[n][1][:5].sum() for n in self.cs]
        r = float(np.sum(1.5 * np.exp(-err / 0.02) + 1.0 * np.exp(-err / 0.005)))           # dense: approach the grip pose; precise: seat it
        r += 0.3 * sum((1 - tb) * (tc > 0) for tb, tc in zip(on_table, touched))             # sticks carried by the fingers, off the table
        r += 0.05 * sum(min(tc, 3) for tc in touched)                                         # finger contact with each stick
        r -= 1.0 * sum(tb * (e < 0.02) for tb, e in zip(on_table, err))                      # v2: a seated stick may not lean on the table
                                                                                              # (v1 seated to ~1 mm but rested a tip on it)
        r -= 0.02 * float(np.sum((a - self.prev_a) ** 2))
        lift = min(d.xpos[self.cs[n][0]][2] for n in self.cs) - scene.TABLE_Z; self.ep["lift"] = max(self.ep["lift"], lift)
        self.best_err = min(self.best_err, float(err.max()))
        ok = err.max() < SUCC_ERR and not any(on_table)
        self.hold = self.hold + 1 if ok else 0
        done = False; success = 0.0
        if self.hold >= HOLD:
            r += 50.0 + 0.5 * (EP_LEN[self.lvl] - self.t); done = True; success = 1.0
        timeout = float(self.t >= EP_LEN[self.lvl] and not done); done = done or bool(timeout)
        self.ep["ret"] += r; self.prev_a = a
        o2 = self._obs()
        info = self._info(success=success, timeout=timeout, unstable=0.0) if done else {}
        if timeout: info["term_obs"] = o2
        return o2, r, done, info

    def _info(self, **kw):
        # keys the shared PPO logger reads (chopstick names reused: max_lift = stick height, pinch_frac = level)
        return dict(ret=self.ep["ret"], max_lift=self.ep["lift"], drop_cs=0.0, drop_obj=0.0, fmax=0.0, f_pinch=0.0, len=self.t, obj="sticks",
                    size=0.0, pinch_frac=float(self.lvl), level=float(self.lvl), best_err=self.best_err, from_pool=False, **kw)

    # ---------------- observation
    def _obs(self, dummy=False):
        if dummy:
            self.wrist_tgt = np.zeros(6); self.prev_a = np.zeros(self.act_dim); self.lvl = 0; mujoco.mj_forward(self.m, self.d)
        d = self.d; R, o = self.hand_frame(); con = self.contacts(); parts = [self.proprio()]
        for n in self.cs:
            b = self.cs[n][0]; back, tip = self.stick_ends_hand(n)
            parts += [back, tip, back - self.tgt[n][0], tip - self.tgt[n][1], 0.1 * d.cvel[b], [con[n][0]], con[n][1]]
        parts.append(np.eye(4)[self.lvl])
        return np.concatenate(parts)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    e = PickupEnv(seed=0); print("obs", e.obs_dim, "act", e.act_dim)
    for lvl in range(4):
        e.level = lvl; e.rng = np.random.default_rng(lvl); o = e.reset(); e.lvl = lvl
        err, sw = e.errors(); con = e.contacts()
        R = 0
        for t in range(40):
            o, r, dn, info = e.step(np.zeros(e.act_dim)); R += r
            if dn: break
        print(f"level {e.lvl}: start err mm {np.round(err * 1e3, 1)} swapped {sw}  table {[con[n][0] for n in e.cs]}  after 40 zero-steps err {np.round(e.errors()[0] * 1e3, 1)} R {R:.1f} done {dn} {info.get('success', '')}")
