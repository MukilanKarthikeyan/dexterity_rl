"""Two Wuji hands playing RoboPianist's 88-key piano.

Each episode plays a piece: random two-hand five-finger exercises in training (piano_music.random_exercise, harder with
`level`), or one of RoboPianist's pieces for evaluation. Control at 25 Hz (20 physics substeps of 2 ms). The policy sees
simulator state (hand joints, fingertips, key angles), the next 0.4 s of the piano roll (which keys should be down at each of
the next 10 steps, as in RoboPianist) and, per finger, the key it should be on now and next and how far away that is.

Actions (52): per hand 20 finger joints and 6 wrist joints. Fingers move between the ready pose and their limits; the wrist's
sideways slide is a velocity command (up to 0.6 m/s along the keyboard), the other wrist joints are position targets.

Score: like RoboPianist, a key is "on" within 0.5 deg of fully down; precision / recall / F1 of on-keys against the piano roll
over all steps of a piece.
"""
import os, numpy as np, mujoco
import piano_scene as PS, piano_music as PM
import typing_scene as TS

DT_CTRL, N_SUB = 0.04, 20
LOOKAHEAD = 10
EV_N, EV_H, EV_KEYS = 24, 2.0, 24     # p6 event observation: notes listed, seconds ahead, keys perceived under each hand
LEAD = 0.5                     # s of silence before the first note, so the hands can get into place
X_RATE = 0.6                   # m/s, wrist sideways slide at full action


def tolerance(x, bound, margin):
    """dm_control rewards.tolerance with a gaussian sigmoid, value 0.1 at `margin` beyond the bound (x >= 0)"""
    d = np.maximum(0.0, x - bound) / margin
    return np.where(x <= bound, 1.0, np.exp(-0.5 * (d * np.sqrt(-2 * np.log(0.1))) ** 2))


REWARD_VERSIONS = {
    "p1": dict(
        summary="RoboPianist's reward: key press (goal keys down, no other key down) + fingering (assigned fingertip near its key) "
                "+ energy penalty.",
        terms=[("Key press", "0.5·mean over goal keys of tol(1 − depression, 0.05, 0.5) + 0.5·(1 if no non-goal key is on)", "RoboPianist"),
               ("Fingering", "mean over assigned fingers of tol(fingertip-to-key distance, 1 cm, 10 cm)", "RoboPianist"),
               ("Energy", "−0.005·Σ|actuator force × joint speed|", "RoboPianist")]),
    "p2": dict(
        summary="On the weighted piano: RoboPianist's terms plus a strike term. A note only sounds if the key is pressed hard and fast "
                "enough for its hammer to reach the string, so the policy has to learn how much force to use.",
        terms=[("Key press", "as p1", "RoboPianist"), ("Fingering", "as p1", "RoboPianist"), ("Energy", "as p1", "RoboPianist"),
               ("Strike", "+1 for each goal note whose hammer hits its string (once per note), −0.5 for each hammer strike on a key "
                          "that should be silent", "ours")]),
    "p3": dict(
        summary="Unweighted piano (dynamics come later). Like the typing reward that worked: no reward for doing nothing, a bonus for "
                "each note that goes down on time, a penalty for each wrong key; fingers are steered to their next key before it is due.",
        terms=[("Key press", "mean over goal keys of tol(1 − depression, 0.05, 0.5) − 0.5·[any non-goal key down]", "RoboPianist's, minus the free 0.5 for silence"),
               ("Note", "+2 for each goal note whose key reaches the bottom (once per note, one step early allowed); −1 for each "
                        "non-goal key that goes down", "ours, as typing t2"),
               ("Fingering", "mean over fingers with a note now or within 0.2 s of tol(fingertip-to-key distance, 1 cm, 10 cm)", "RoboPianist's, plus lookahead"),
               ("Energy", "as p1", "RoboPianist")]),
}
P4 = dict(
    summary="Everything that made typing work, ported: 50 Hz control, fingers move ±1.0 rad about the ready pose (typing: ±0.7; not to their limits), "
            "a smoothness penalty, typing's sharp proximity reward, idle fingers hovering just above their keys, per-note bonuses with "
            "an on-time bonus and a clean-streak bonus, a per-key penalty for holding wrong keys, press detection with hysteresis, "
            "start-position noise and held-out-key scale practice.",
    terms=[("Key press", "mean over goal keys of tol(1 − depression, 0.05, 0.5) − 0.2 per non-goal key held down", "RoboPianist's / typing's held-key penalty"),
           ("Note", "per goal note reaching the bottom: +3 if no wrong key since the last good note, else +2, plus +1·max(0, 1 − |lateness|/0.1 s)"
                    "; ×0.4 if pressed by a finger other than the score's; −1 per non-goal key going down (keys re-arm only after rising above half travel)", "typing t2's press bonus, clean bonus, speed bonus"),
           ("Fingering", "fingers with a note now or within 0.2 s: tol(tip-to-key, 1 cm, 10 cm) + 0.3·(1 − tanh(d / 2 cm))", "RoboPianist's + typing's proximity"),
           ("Hover", "fingers with nothing to play: 0.1·(1 − tanh(max(0, height above the key tops − 1 cm) / 2 cm))", "ours: a pianist's resting hand"),
           ("Smoothness", "−0.01·Σ(a − a_prev)²", "typing's"),
           ("Energy", "as p1", "RoboPianist")])
REWARD_VERSIONS["p4"] = P4
REWARD_VERSIONS["p4s"] = P4         # p4 + posture: idle fingers pulled to the ready pose, finger-joint speed penalised
FSCALE = 1.0               # p4 finger action range (rad) about the ready pose; typing used 0.7, piano keys need a deeper press
WRIST_DOWN = 0.012          # p3: ready pose 12 mm lower, so a modest finger bend reaches the bottom of a key


class PianoEnv:
    def __init__(self, seed=0, render=False, reward_v="p1", weighted=False, obs_v="grid"):
        self.rng = np.random.default_rng(seed); self.reward_v = reward_v; self.weighted = weighted
        self.obs_v = obs_v          # "grid": RoboPianist's 88-key x 0.4 s roll (p1-p5); "events": notes as a list in the wrist frame (p6)
        self.p4 = reward_v in ("p4", "p4s"); self.posture = reward_v == "p4s"
        # p4 (from typing): 50 Hz control; the piano roll lookahead still covers 0.4 s (10 rows, every 2nd step)
        self.dt, self.nsub, self.stride = (0.02, 10, 2) if self.p4 else (DT_CTRL, N_SUB, 1)
        self.p_scale = 0.3 if self.p4 else 0.0; self.p_corpus = 0.0
        self.level = 0; self.seconds = 8.0; self.piece = None; self.on_sub = None
        self.m = PS.build(cams=render, weighted=weighted).compile(); self.d = mujoco.MjData(self.m); m = self.m
        self.fing_a = {s: [m.actuator(f"{s}_{f}J{k}").id for f in ("TH", "FF", "MF", "RF", "LF") for k in range(4)] for s in "lr"}
        self.wrist_a = {s: [m.actuator(f"a_{s}_{j}").id for j in ("wx", "wy", "wz", "wr1", "wr2", "wr3")] for s in "lr"}
        self.fing_dof = np.array([m.jnt_dofadr[m.actuator_trnid[a_, 0]] for s_ in "lr" for a_ in self.fing_a[s_]])
        self.act_ids = np.array(self.fing_a["l"] + self.wrist_a["l"] + self.fing_a["r"] + self.wrist_a["r"]); self.act_dim = len(self.act_ids)
        self.x_act = np.array([self.act_ids.tolist().index(self.wrist_a[s][0]) for s in "lr"])      # action slots of the sideways slides
        c0 = np.zeros(m.nu); lo, hi = np.zeros(m.nu), np.zeros(m.nu)
        for s in "lr":
            for f in ("TH", "FF", "MF", "RF", "LF"):
                for k in range(4):
                    a = m.actuator(f"{s}_{f}J{k}").id; c0[a] = PS.READY_THUMB[s][k] if f == "TH" else PS.READY.get(f"J{k}", 0.0)
                    lo[a], hi[a] = m.actuator_ctrlrange[a]
            for j, a in zip(("wx", "wy", "wz", "wr1", "wr2", "wr3"), self.wrist_a[s]):
                r = m.jnt_range[m.joint(f"{s}_{j}").id]; lo[a], hi[a] = r * (1.0 if j[1] in "xyz" else 0.7)
        if reward_v in ("p3", "p4", "p4s"):
            for s_ in "lr": c0[self.wrist_a[s_][2]] -= WRIST_DOWN
        if self.p4:                                        # typing-style action scale: fingers ±FSCALE rad about the ready pose (typing: 0.7)
            for s_ in "lr":
                for a_ in self.fing_a[s_]:
                    r_ = m.actuator_ctrlrange[a_]; lo[a_] = max(r_[0], c0[a_] - FSCALE); hi[a_] = min(r_[1], c0[a_] + FSCALE)
        self.c0, self.lo, self.hi = c0, lo, hi
        self.key_q = np.array([m.joint(f"kj_{k}").qposadr[0] for k in range(PS.NUM_KEYS)])
        self.key_max = np.array([m.jnt_range[m.joint(f"kj_{k}").id][1] for k in range(PS.NUM_KEYS)])
        self.key_site = np.array([m.site(f"ks_{k}").id for k in range(PS.NUM_KEYS)])
        self.wrist_b = {s_: m.body(f"{s_}_wrist_r3").id for s_ in "lr"}
        self.tips = np.array([m.site(f"{s}_{t}").id for s in "rl" for t in TS.FINGER_TIPS])    # finger order 0-4 right, 5-9 left
        self.hq = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith(("l_", "r_"))])
        self.hv = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name.startswith(("l_", "r_"))])
        self.hand_act = self.act_ids
        if weighted:
            self.ham_q = np.array([m.joint(f"hj_{k}").qposadr[0] for k in range(PS.NUM_KEYS)])
            self.ham_v = np.array([m.joint(f"hj_{k}").dofadr[0] for k in range(PS.NUM_KEYS)])
            self.ham_top = np.array([m.jnt_range[m.joint(f"hj_{k}").id][1] for k in range(PS.NUM_KEYS)])
        self.reset(); self.obs_dim = len(self.obs())

    # ---------- music ----------
    def reset(self, piece=None):
        m, d = self.m, self.d; mujoco.mj_resetData(m, d)
        for a in range(m.nu):                     # joints start at their ready targets (wrist joints at 0)
            j = m.actuator_trnid[a, 0]; d.qpos[m.jnt_qposadr[j]] = np.clip(self.c0[a], *m.jnt_range[j]) if m.jnt_limited[j] else self.c0[a]
        d.ctrl[:] = self.c0
        if piece is None and self.piece is None:
            u = self.rng.random()
            if u < self.p_corpus: piece = PM.corpus_excerpt(self.rng, self.seconds, self.level)        # real music (held-out split excluded)
            elif u < self.p_corpus + self.p_scale: piece = PM.scale_exercise(self.rng, self.seconds)
        notes = piece if piece is not None else (self.piece if self.piece is not None else PM.random_exercise(self.rng, self.seconds, self.level))
        self.notes = notes
        self.G, self.F, end = PM.roll(notes, self.dt, lead=LEAD)
        self.T = len(self.G) + 2                                        # play to the end of the last note
        pad = LOOKAHEAD * self.stride + 2
        self.G = np.concatenate([self.G, np.zeros((pad, PS.NUM_KEYS), bool)])
        self.F = np.concatenate([self.F, np.full((pad, 10), -1, np.int16)])
        # start each wrist over the first notes its hand plays (else at home)
        for s, fr in (("r", range(0, 5)), ("l", range(5, 10))):
            ks = [k for k in self.F[:, list(fr)].ravel() if k >= 0][:3]
            if ks:
                x = np.clip(np.mean(PS.KEY_X[ks]) - (PS.KEY_X[PS.HOME_KEY[s]]), -PS.WRIST_RANGE[0], PS.WRIST_RANGE[0])
                d.qpos[m.joint(f"{s}_wx").qposadr[0]] = x; d.ctrl[self.wrist_a[s][0]] = x
        if self.p4:                                                     # typing's start noise on the wrist position
            for s_ in "lr":
                for j in ("wx", "wy", "wz"):
                    qa = m.joint(f"{s_}_{j}").qposadr[0]; d.qpos[qa] += self.rng.normal(0, 0.004)
                    if j != "wx": d.ctrl[self.wrist_a[s_][("wx", "wy", "wz").index(j)]] = self.c0[self.wrist_a[s_][("wx", "wy", "wz").index(j)]]
        mujoco.mj_forward(m, d)
        self.t = 0; self.prev_a = np.zeros(self.act_dim); self.xcmd = np.array([d.ctrl[self.wrist_a["l"][0]], d.ctrl[self.wrist_a["r"][0]]])
        self.struck = np.zeros(PS.NUM_KEYS, bool); self.strike_v = np.zeros(PS.NUM_KEYS); self.armed = np.ones(PS.NUM_KEYS, bool)
        self.ham_pv = np.zeros(PS.NUM_KEYS); self.credited = np.zeros(PS.NUM_KEYS, bool); self.stp = self.sfp = self.son = 0
        self.nf_total = self.nf_right = 0; self.used = np.zeros(10, int)
        self.armed_k = np.ones(PS.NUM_KEYS, bool); self.onset_t = np.full(PS.NUM_KEYS, -1); self.clean = True
        self.was_on = np.zeros(PS.NUM_KEYS, bool); self.ncred = np.zeros(PS.NUM_KEYS, bool)
        self.tp = self.fp = self.fn = 0; self.ep = dict(ret=0.0, energy=0.0); self.on = np.zeros(PS.NUM_KEYS, bool)
        return self.obs()

    # ---------- dynamics ----------
    def key_state(self): return np.clip(self.d.qpos[self.key_q] / self.key_max, 0, 1.2)

    def step(self, a):
        a = np.clip(a, -1, 1); d, m = self.d, self.m
        tgt = self.c0.copy(); ids = self.act_ids; c = self.c0[ids]
        tgt[ids] = np.where(a >= 0, c + a * (self.hi[ids] - c), c + a * (c - self.lo[ids]))       # ready pose at 0, limits at ±1
        self.xcmd = np.clip(self.xcmd + X_RATE * self.dt * a[self.x_act], -PS.WRIST_RANGE[0], PS.WRIST_RANGE[0])
        tgt[[self.wrist_a["l"][0], self.wrist_a["r"][0]]] = self.xcmd
        d.ctrl[:] = tgt
        self.struck[:] = False
        for k in range(self.nsub):
            mujoco.mj_step(m, d)
            if self.weighted: self.hammers()
            if self.on_sub: self.on_sub(k)
        q = d.qpos[self.key_q]; self.on = q >= self.key_max - PS.ON_THRESHOLD     # at or past the bottom (the stop is soft: hard presses overshoot)
        unstable = not np.isfinite(d.qpos).all()
        r = self.reward(a)
        self.t += 1; done = self.t >= self.T or unstable
        if unstable: r = -5.0
        self.prev_a = a; self.ep["ret"] += r
        info = None
        if done:
            P = self.tp / max(self.tp + self.fp, 1); R = self.tp / max(self.tp + self.fn, 1)
            info = dict(ret=self.ep["ret"], precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9), level=self.level, notes=len(self.notes),
                        energy=self.ep["energy"] / self.t, unstable=float(unstable))
            if self.p4:                                         # finger use: share of notes played with the score's finger
                info.update(right_finger=self.nf_right / max(self.nf_total, 1), fingers_used=float(np.sum(self.used > 0)),
                            posture=self.ep.get("posture", 0.0) / max(self.t, 1))
            if self.weighted:                                   # sounded notes: struck hard enough to hit the string
                sP = self.stp / max(self.stp + self.sfp, 1); sR = self.stp / max(self.son, 1)
                info.update(sf1=2 * sP * sR / max(sP + sR, 1e-9), sprecision=sP, srecall=sR)
        return self.obs(safe=unstable), r, done, info

    def hammers(self):
        """per physics step: which hammers hit their string (top of the slide while moving up), and how fast"""
        hq = self.d.qpos[self.ham_q]; hit = self.armed & (hq >= self.ham_top - 0.0003) & (self.ham_pv > 0)
        if hit.any(): self.struck |= hit; self.strike_v[hit] = self.ham_pv[hit]; self.armed &= ~hit
        self.armed |= hq < self.ham_top - 0.003; self.ham_pv = self.d.qvel[self.ham_v].copy()

    def strikes(self, g):
        """note-level score of the sound: a goal note is sounded once its hammer strikes while the key should be down"""
        onset = g & ~(self.G[self.t - 1] if self.t > 0 else np.zeros_like(g))
        gw = g | (self.G[self.t + 1] if self.t + 1 < self.T else False)         # one step (40 ms) early still counts
        self.credited &= gw; self.son += int(onset.sum())
        good = self.struck & gw & ~self.credited; bad = self.struck & ~gw
        self.credited |= good; self.stp += int(good.sum()); self.sfp += int(bad.sum())
        return float(good.sum()), float(bad.sum())

    def reward_p4(self, a, g, on, ks):
        d = self.d; t = self.t
        prev_g = self.G[t - 1] if t > 0 else np.zeros_like(g)
        self.onset_t[g & ~prev_g] = t
        gw = g | (self.G[t + 1] if t + 1 < self.T else False)
        q = d.qpos[self.key_q]
        new = on & self.armed_k                                     # press events with hysteresis (re-arm above half travel)
        self.armed_k = (self.armed_k & ~on) | (q < 0.5 * self.key_max)
        self.ncred &= gw
        good = new & gw & ~self.ncred; bad = new & ~gw; self.ncred |= good | (on & gw)
        kp = (float(np.mean(tolerance(1 - ks[g], 0.05, 0.5))) if g.any() else 0.0) - 0.2 * float(np.sum(on & ~g))
        tips_now = d.site_xpos[self.tips]
        for k in np.flatnonzero(good):
            late = abs(t - self.onset_t[k]) * self.dt if self.onset_t[k] >= 0 else 0.0
            bonus = (3.0 if self.clean else 2.0) + 1.0 * max(0.0, 1.0 - late / 0.1); self.clean = True
            # which finger pressed it: the fingertip nearest the key's press spot. Full bonus only for the score's finger, so the
            # policy plays with all ten fingers as written (typing had no assigned finger and ended up pecking with two)
            want = [j for j in range(10) if k in (self.F[t, j], self.F[min(t + 1, self.T - 1), j])]
            who = int(np.argmin(np.linalg.norm(tips_now - d.site_xpos[self.key_site[k]], axis=1)))
            self.nf_total += 1; self.used[who] += 1
            if want and who in want: self.nf_right += 1
            elif want: bonus *= 0.2 if self.posture else 0.4         # p4s: the score's finger matters more
            kp += bonus
        if bad.any(): kp -= 1.0 * float(bad.sum()); self.clean = False
        h = int(round(0.2 / self.dt)); F2 = self.F[t:t + h + 1]; f = np.full(10, -1)
        for j in range(10):
            nz = F2[:, j][F2[:, j] >= 0]
            if len(nz): f[j] = nz[0]
        act = f >= 0; tips = d.site_xpos[self.tips]; fing = 0.0
        if act.any():
            dist = np.linalg.norm(tips[act] - d.site_xpos[self.key_site[f[act]]], axis=1)
            fing = float(np.mean(tolerance(dist, 0.01, 0.1) + 0.3 * (1 - np.tanh(dist / 0.02))))
        if (~act).any():                                            # idle fingers rest just above the keys
            top = PS.WH + 0.002
            hgt = np.maximum(0.0, tips[~act, 2] - top - 0.01)
            fing += 0.1 * float(np.mean(1 - np.tanh(hgt / 0.02)))
        fing -= 0.01 * float(np.sum((a - self.prev_a) ** 2))
        if self.posture:                                            # p4s: tendon fingers stay near the relaxed ready pose
            # finger j's 4 actions: right fingers 0-4 -> a[26 + 4j:], left fingers 5-9 -> a[4(j - 5):] (action 0 = ready pose)
            fa = np.stack([a[26 + 4 * j:30 + 4 * j] if j < 5 else a[4 * (j - 5):4 * (j - 5) + 4] for j in range(10)])
            dev = np.mean(fa ** 2, axis=1)                          # per finger, 0 at the ready pose, 1 at the limits
            jv = self.d.qvel[self.fing_dof]
            pen = 0.3 * float(np.mean(dev[~act])) if (~act).any() else 0.0      # idle fingers: strong pull back to ready
            pen += 0.05 * float(np.mean(dev[act])) if act.any() else 0.0         # playing fingers: only a mild pull
            pen += 0.0005 * float(np.mean(jv ** 2))                               # fast finger-joint motion
            fing -= pen; self.ep["posture"] = self.ep.get("posture", 0.0) + float(np.mean(dev))
        return kp, fing

    def reward(self, a):
        d, m = self.d, self.m; g = self.G[self.t]; on = self.on
        self.tp += int(np.sum(on & g)); self.fp += int(np.sum(on & ~g)); self.fn += int(np.sum(~on & g))
        ks = self.key_state()
        kp = (0.5 * float(np.mean(tolerance(1 - ks[g], 0.05, 0.5))) if g.any() else 0.0) + 0.5 * (1.0 - float(np.any(on & ~g)))
        f = self.F[self.t]; act = f >= 0
        if act.any():
            dist = np.linalg.norm(d.site_xpos[self.tips[act]] - d.site_xpos[self.key_site[f[act]]], axis=1)
            fing = float(np.mean(tolerance(dist, 0.01, 0.1)))
        else: fing = 0.0
        jd = m.actuator_trnid[self.act_ids, 0]
        power = np.abs(d.actuator_force[self.act_ids] * d.qvel[m.jnt_dofadr[jd]])
        en = 0.005 * float(np.sum(power)); self.ep["energy"] += en
        if self.reward_v == "p3":
            gw = g | (self.G[self.t + 1] if self.t + 1 < self.T else False)
            new = on & ~self.was_on; self.ncred &= gw
            good = new & gw & ~self.ncred; bad = new & ~gw; self.ncred |= good | (on & gw); self.was_on = on.copy()
            kp = (float(np.mean(tolerance(1 - ks[g], 0.05, 0.5))) if g.any() else 0.0) - 0.5 * float(np.any(on & ~g))
            kp += 2.0 * float(good.sum()) - 1.0 * float(bad.sum())
            F2 = self.F[self.t:self.t + 6]; f = np.full(10, -1)                  # each finger's current or next key within 0.2 s
            for j in range(10):
                nz = F2[:, j][F2[:, j] >= 0]
                if len(nz): f[j] = nz[0]
            act = f >= 0
            if act.any():
                dist = np.linalg.norm(d.site_xpos[self.tips[act]] - d.site_xpos[self.key_site[f[act]]], axis=1)
                fing = float(np.mean(tolerance(dist, 0.01, 0.1)))
            else: fing = 0.0
        if self.p4: kp, fing = self.reward_p4(a, g, on, ks)
        r = kp + fing - en
        if self.weighted:
            good, bad = self.strikes(g)
            if self.reward_v == "p2": r += 1.0 * good - 0.5 * bad
        return r

    # ---------- observations ----------
    def obs(self, safe=False):
        d = self.d
        if safe: return np.zeros(self.obs_dim if hasattr(self, "obs_dim") else 1, np.float32)
        if self.obs_v == "events": return self.obs_events()
        tips = d.site_xpos[self.tips]                                      # 10 x 3
        t = self.t; S = self.stride; goal = self.G[t:t + LOOKAHEAD * S:S].astype(np.float32).ravel()
        per = []
        for i in range(10):                                               # per finger: key now (or next) relative to the tip, flags
            k = self.F[t, i]; now = k >= 0
            if not now:
                fut = np.flatnonzero(self.F[t:t + LOOKAHEAD * S, i] >= 0)
                k = self.F[t + fut[0], i] if len(fut) else -1; when = fut[0] / (LOOKAHEAD * S) if len(fut) else 1.0
            else: when = 0.0
            if k >= 0: per += list((d.site_xpos[self.key_site[k]] - tips[i]) * 10) + [1.0, float(now), when]
            else: per += [0, 0, 0, 0, 0, 1.0]
        wx = np.array([d.qpos[self.m.joint(f"{s}_wx").qposadr[0]] for s in "lr"])
        return np.concatenate([d.qpos[self.hq], 0.1 * d.qvel[self.hv], (tips - np.array([0, 0.05, 0])).ravel() * 5, self.key_state(),
                               self.on.astype(np.float32), goal, np.array(per), self.xcmd * 3, wx * 3, self.prev_a]).astype(np.float32)

    def obs_events(self):
        """p6: what a real robot could know. Proprioception (joints, fingertips in the wrist frame), keys perceived by a camera
        and expressed in each wrist's frame, and the score as a list of upcoming notes (2 s ahead) with each note's key position
        in its hand's wrist frame and relative to its assigned fingertip. No absolute 88-key grid, so a pattern played an
        octave higher looks the same to the policy."""
        d = self.d; tips = d.site_xpos[self.tips]; now = self.t * self.dt - LEAD
        W = {s: (d.xpos[self.wrist_b[s]].copy(), d.xmat[self.wrist_b[s]].reshape(3, 3).copy()) for s in "lr"}
        loc = lambda s, p: (W[s][1].T @ (p - W[s][0])) * 10                  # world point -> wrist frame, dm
        prop = [d.qpos[self.hq], 0.1 * d.qvel[self.hv]]
        for i in range(10): prop.append(loc("r" if i < 5 else "l", tips[i]))
        # local keyboard under each hand: 24 keys around the wrist (depression, on, should be down now, position in wrist frame)
        g = self.G[min(self.t, len(self.G) - 1)]; ks = self.key_state(); kp = d.site_xpos[self.key_site]
        for s in "rl":
            k0 = int(np.argmin(np.abs(PS.KEY_X - W[s][0][0]))) - EV_KEYS // 2
            for k in range(k0, k0 + EV_KEYS):
                if 0 <= k < PS.NUM_KEYS: prop.append(np.r_[ks[k], float(self.on[k]), float(g[k]), loc(s, kp[k]), 1.0])
                else: prop.append(np.zeros(7))
        # upcoming notes, soonest first: wrist-frame key position, key - assigned tip, onset / release in s, held now, black, finger
        up = sorted((n for n in self.notes if n[2] > now and n[1] < now + EV_H and 0 <= n[0] - PS.LOWEST_MIDI < PS.NUM_KEYS), key=lambda n: (n[1], n[0]))
        for p, st, en, f in up[:EV_N]:
            k = p - PS.LOWEST_MIDI; s = "r" if f < 5 else "l"; oh = np.zeros(10); oh[f] = 1
            prop.append(np.r_[loc(s, kp[k]), (kp[k] - tips[f]) * 10, max(st - now, 0) / EV_H, (en - now) / EV_H, float(st <= now),
                              float(PS.KEY_BLACK[k]), oh, 1.0])
        prop += [np.zeros(21)] * (EV_N - min(len(up), EV_N))
        wx = np.array([d.qpos[self.m.joint(f"{s}_wx").qposadr[0]] for s in "lr"])
        prop += [self.xcmd * 3, wx * 3, self.prev_a]
        return np.concatenate([np.ravel(x) for x in prop]).astype(np.float32)

    def render_frame(self, r, cams=("cam_player", "cam_front")):
        ims = []
        for cam in cams: r.update_scene(self.d, camera=cam); ims.append(r.render())
        return ims


if __name__ == "__main__":
    import time
    e = PianoEnv(seed=0)
    print("obs", e.obs_dim, "act", e.act_dim, "steps", e.T)
    t0 = time.time(); n = 0; done = False
    while not done:
        o, r, done, info = e.step(np.zeros(e.act_dim)); n += 1
    print(f"{n} steps in {time.time() - t0:.2f} s ({(time.time() - t0) / n * 1000:.1f} ms/step)", info)
