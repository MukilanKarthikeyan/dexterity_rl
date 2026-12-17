"""Chopstick pick-up environment: Wuji hand2 + 2 free pointed chopsticks + 1 randomized object.
Teacher obs = privileged state; student obs = 4 RGB cameras + proprioception (see student_obs)."""
import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(__file__))
import scene, grip_search as gs

CTRL_DT = 0.04          # 25 Hz policy
EP_LEN = 200            # 8 s
LIFT_H = 0.06           # success: object >= 6 cm above its rest height ...
HOLD_STEPS = 25         # ... held for 1 s, chopsticks still in hand
F_MIN, F_MAX = 0.05, 4.0


GRIPS = {"current": "data/prior/grip_state.npz",             # video-prior CEM grip: sticks cross the palm (grip_search.py)
         "textbook": "data/prior/grip_textbook_state.npz"}    # ablation: textbook / demo-video hold (grip_textbook.py)


def settled_grip(grip="current"):
    """Settled state (hand-frame) right after the CEM-synthesised grip closed on the chopsticks and held."""
    path = os.path.join(scene.ROOT, GRIPS[grip])
    if grip != "current": return dict(np.load(path))
    if os.path.exists(path): return dict(np.load(path))
    p = np.load(os.path.join(scene.ROOT, "data/prior/grip.npz"))["params"]
    st = gs.evaluate(p, return_state=True)["state"]
    np.savez(path, **st); return st


class ChopstickEnv:
    def __init__(self, seed=0, render=False, img=64, obj_types=None, grip="current", hand="open", obj_set="small", pretty=False):
        """Ablation options (defaults = the main line):
          grip:    "current" (palm-crossing CEM grip) | "textbook" (demo-video hold, data/prior/grip_textbook*.npz)
          hand:    "open" (26-D: wrist 6 + all 20 finger targets) | "fixed" (7-D: wrist 6 + one open/close synergy, a line
                   inside the open hand's action box chosen per grip by src/synergy.py; no other finger motion)
          obj_set: "small" (0.6-2.4 cm, the task) | "medium" (3-5 cm, irregular proportions, like the demo video's objects)"""
        assert grip in GRIPS and hand in ("open", "fixed") and obj_set in ("small", "medium")
        self.grip, self.hand, self.obj_set = grip, hand, obj_set
        self.m = self.build_spec(pretty).compile(); self.d = mujoco.MjData(self.m); m = self.m
        self.d_scratch = mujoco.MjData(m)    # mj_setConst works in a scratch MjData so the live state is untouched
        self.rng = np.random.default_rng(seed)
        P = np.load(os.path.join(scene.ROOT, "data/prior/grip_prior.npz"))
        self.prior_mu, self.prior_icov = P["mu"], np.linalg.inv(P["cov"] + 0.02 * np.eye(20))
        self.prior_sd = np.sqrt(np.diag(P["cov"]))
        self.hq = np.array([m.joint(n).qposadr[0] for n in P["names"]]); self.hv = np.array([m.joint(n).dofadr[0] for n in P["names"]])
        self.hu = np.array([m.actuator("r_" + a).id for a in [m.actuator(i).name[2:] for i in range(m.nu) if m.actuator(i).name.startswith("r_")]])
        wn = ["wx", "wy", "wz", "wr1", "wr2", "wr3"]
        self.wq = np.array([m.joint(n).qposadr[0] for n in wn]); self.wv = np.array([m.joint(n).dofadr[0] for n in wn])
        self.wu = np.array([m.actuator("a_" + n).id for n in wn])
        self.G = settled_grip(grip)
        self.names = list(P["names"])
        self.syn = None
        if hand == "fixed":    # one DoF: a straight line inside the open hand's action box, chosen per grip by src/synergy.py
            self.syn = 1.2 * self.prior_sd * np.load(os.path.join(scene.ROOT, f"data/prior/synergy_{grip}.npy"))
        self.cs = {n: (m.body(n).id, m.joint(n + "_free").qposadr[0], m.joint(n + "_free").dofadr[0], m.geom(n + "_geom").id) for n in ["cs_upper", "cs_lower"]}
        self.objs = {t: (m.body("obj_" + t).id, m.joint("obj_" + t + "_free").qposadr[0], m.joint("obj_" + t + "_free").dofadr[0], m.geom("obj_" + t + "_geom").id) for t in scene.OBJ_TYPES}
        self.obj_types = obj_types or scene.OBJ_TYPES
        self.hand_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("r_") and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.table = m.geom("table").id
        self.n_sub = int(round(CTRL_DT / m.opt.timestep))
        self.act_dim = 26 if hand == "open" else 7
        self.wrist_home = np.array([0.0, 0.0, 0.265, 0.0, 0.0, -0.2])     # tilted so the sticks point ~45 deg down, like a human grip
        if grip == "textbook":    # thumb up, fingers forward (grip_textbook.WRIST_HOME), lowered so the stick tips sit where the current grip's do
            ref_z = self._tip_height(settled_grip("current"), self.wrist_home)
            gt_home = np.load(os.path.join(scene.ROOT, "data/prior/grip_textbook.npz"))["wrist_home"]
            wh = np.array([0.0, 0.0, 0.265, *gt_home[3:]]); wh[2] += ref_z - self._tip_height(self.G, wh); self.wrist_home = wh
        self.spawn_r = 0.06
        self.drop_pen = 15.0           # reward lost when a lifted object falls back to the table (v6 trains with 60)
        self.slip_pen = 0.0            # per step the object is off the table but no longer pinched, i.e. slipping out (v6: 2)
        self.prev_air = False
        self.lift_target = LIFT_H      # success height; the trainer raises it 3 -> 6 cm as a curriculum, eval uses 6 cm
        self.obj_p = None              # sampling weights over obj_types (None = uniform)
        self.start_pool, self.p_start_pool = None, 0.0
        self.renderer = mujoco.Renderer(m, img, img) if render else None
        self.cam_ids = [m.camera(c).id for c in scene.CAM_NAMES]
        self.base_friction = {k: m.geom_friction[v[3]].copy() for k, v in {**self.cs, **self.objs}.items()}
        self.obs_dim = len(self._obs_teacher(dummy=True))

    def build_spec(self, pretty):
        """Scene spec; subclasses (sort_env) add geometry here."""
        return scene.build(pretty=pretty)

    # ---------------- helpers
    def _tip_height(self, G, wh):
        """Mean stick-tip height with the wrist at wh and the sticks where grip G holds them (kinematics only, scratch data)."""
        m, d = self.m, self.d_scratch; mujoco.mj_resetData(m, d)
        d.qpos[self.wq] = wh; d.qpos[self.hq] = G["q_hand"]; mujoco.mj_kinematics(m, d)
        b = m.body("wrist_r3").id; R = d.xmat[b].reshape(3, 3); o = d.xpos[b].copy()
        for n in ("cs_upper", "cs_lower"):
            qa = m.joint(n + "_free").qposadr[0]; q = np.zeros(4); mujoco.mju_mat2Quat(q, (R @ G[n + "_mat"]).flatten())
            d.qpos[qa:qa + 3] = o + R @ G[n + "_pos"]; d.qpos[qa + 3:qa + 7] = q
        mujoco.mj_kinematics(m, d)
        return 0.5 * (d.site("cs_upper_tip").xpos[2] + d.site("cs_lower_tip").xpos[2])

    def hand_frame(self):
        b = self.d.body("wrist_r3"); return b.xmat.reshape(3, 3).copy(), b.xpos.copy()

    def tips(self):
        return self.d.site("cs_upper_tip").xpos.copy(), self.d.site("cs_lower_tip").xpos.copy()

    def stick_offsets(self):
        R, o = self.hand_frame(); out = []
        for n in self.cs:
            b = self.cs[n][0]
            out.append(np.linalg.norm((self.d.xpos[b] - o) @ R - self.G[n + "_pos"]))
        return np.array(out)

    def contact_forces(self):
        """normal force of upper/lower stick on the object, hand-object, table-object, stick-table (N);
        also stores self.n_up / self.n_lo: force-weighted direction each stick pushes the object (world frame)."""
        d, m = self.d, self.m; og = self.objs[self.obj][3]; f = np.zeros(6); c6 = np.zeros(6)
        ug, lg = self.cs["cs_upper"][3], self.cs["cs_lower"][3]
        self.n_up = np.zeros(3); self.n_lo = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]; a, b = c.geom1, c.geom2; pair = {a, b}
            if og in pair or (pair & {ug, lg} and self.table in pair):
                mujoco.mj_contactForce(m, d, i, c6); fn = abs(c6[0])
                n = c.frame[:3] * (1.0 if b == og else -1.0)      # contact normal points geom1 -> geom2; make it "into the object"
                if pair == {og, ug}: f[0] += fn; self.n_up += fn * n
                elif pair == {og, lg}: f[1] += fn; self.n_lo += fn * n
                elif og in pair and (pair & self.hand_geoms): f[2] += fn
                elif og in pair and self.table in pair: f[3] += fn
                elif self.table in pair:
                    tip = d.site("cs_upper_tip" if ug in pair else "cs_lower_tip").xpos
                    if np.linalg.norm(c.pos - tip) < 0.03: f[4] += fn      # tip touching the table: fine when picking things up
                    else: f[5] += fn                                     # shaft lying on the table: what we want to avoid
        return f

    def stick_pitch(self):
        """angle (rad) of each chopstick below horizontal, tip pointing down = positive"""
        return np.array([np.arcsin(np.clip(-self.d.xmat[self.cs[n][0]].reshape(3, 3)[2, 2], -1, 1)) for n in self.cs])

    def antipodal(self, f):
        """both sticks push with >F_MIN and from roughly opposite sides of the object (a real pinch, not pressing from above)"""
        if f[0] < F_MIN or f[1] < F_MIN: return False, 1.0
        nu, nl = self.n_up / np.linalg.norm(self.n_up), self.n_lo / np.linalg.norm(self.n_lo)
        c = float(nu @ nl); return c < -0.3, c

    def set_object(self, t):
        m, d = self.m, self.d
        for k, (b, qa, da, g) in self.objs.items():      # park every object far away, weightless
            d.qpos[qa:qa + 7] = [3 + scene.OBJ_TYPES.index(k) * 0.3, 3, 0.5, 1, 0, 0, 0]; d.qvel[da:da + 6] = 0
            m.body_gravcomp[b] = 1.0
        b, qa, da, g = self.objs[t]; m.body_gravcomp[b] = 0.0; r = self.rng
        med = self.obj_set == "medium"; rho = (200, 600) if med else (400, 1100)   # medium: food-like density, 3-5 cm, uneven proportions
        if med and t == "cylinder":
            rad, hh = r.uniform(0.015, 0.025), r.uniform(0.008, 0.02); size = [rad, hh, 0]; rest = hh; aabb = [rad, rad, hh]; vol = np.pi * rad ** 2 * 2 * hh
            I = lambda M: [M * (3 * rad ** 2 + 4 * hh ** 2) / 12] * 2 + [M * rad ** 2 / 2]
        elif med and t == "cube":     # irregular block: three different half-extents
            hx, hy, hz = r.uniform(0.015, 0.025), r.uniform(0.01, 0.025), r.uniform(0.008, 0.02); size = [hx, hy, hz]; rest = hz; aabb = [hx, hy, hz]
            vol = 8 * hx * hy * hz; I = lambda M: [M * (4 * hy ** 2 + 4 * hz ** 2) / 12, M * (4 * hx ** 2 + 4 * hz ** 2) / 12, M * (4 * hx ** 2 + 4 * hy ** 2) / 12]
        elif med and t == "sphere":
            rad = r.uniform(0.015, 0.025); size = [rad, 0, 0]; rest = rad; aabb = [rad] * 3; vol = 4 / 3 * np.pi * rad ** 3; I = lambda M: [0.4 * M * rad ** 2] * 3
        elif med:  # pill: long capsule, 3-5 cm
            rad, hh = r.uniform(0.008, 0.013), r.uniform(0.008, 0.015); size = [rad, hh, 0]; rest = rad; aabb = [rad, rad, rad + hh]
            vol = np.pi * rad ** 2 * 2 * hh + 4 / 3 * np.pi * rad ** 3; I = lambda M: [M * (3 * rad ** 2 + 4 * hh ** 2) / 12 + 0.4 * M * rad ** 2] * 2 + [0.5 * M * rad ** 2]
        elif t == "cylinder":
            rad, hh = r.uniform(0.005, 0.012), r.uniform(0.005, 0.02); size = [rad, hh, 0]; rest = hh; aabb = [rad, rad, hh]; vol = np.pi * rad ** 2 * 2 * hh
            I = lambda M: [M * (3 * rad ** 2 + 4 * hh ** 2) / 12] * 2 + [M * rad ** 2 / 2]
        elif t == "cube":
            h = r.uniform(0.005, 0.012); size = [h, h, h]; rest = h; aabb = [h] * 3; vol = 8 * h ** 3; I = lambda M: [M * (2 * h) ** 2 / 6] * 3
        elif t == "sphere":
            rad = r.uniform(0.005, 0.012); size = [rad, 0, 0]; rest = rad; aabb = [rad] * 3; vol = 4 / 3 * np.pi * rad ** 3; I = lambda M: [0.4 * M * rad ** 2] * 3
        else:  # pill: capsule lying on its side
            rad, hh = r.uniform(0.003, 0.006), r.uniform(0.004, 0.010); size = [rad, hh, 0]; rest = rad; aabb = [rad, rad, rad + hh]
            vol = np.pi * rad ** 2 * 2 * hh + 4 / 3 * np.pi * rad ** 3; I = lambda M: [M * (3 * rad ** 2 + 4 * hh ** 2) / 12 + 0.4 * M * rad ** 2] * 2 + [0.5 * M * rad ** 2]
        m.geom_size[g] = size; m.geom_aabb[g] = [0, 0, 0] + aabb; m.geom_rbound[g] = np.linalg.norm(aabb)
        M = r.uniform(*rho) * vol; m.body_mass[b] = M; m.body_inertia[b] = I(M)
        mujoco.mj_setConst(m, self.d_scratch)   # recompute invweight0 etc. for the new mass, else contacts are far too stiff
        fr = r.uniform(0.5, 1.0); m.geom_friction[g, 0] = fr
        for n in self.cs: m.geom_friction[self.cs[n][3], 0] = r.uniform(0.5, 0.9)
        # place in front of the chopstick tips' rest projection
        tu, tl = self.tips(); c = 0.5 * (tu + tl)
        tall = 2 * rest > min(tu[2], tl[2]) - scene.TABLE_Z - 0.012
        for _ in range(50):     # spawn disc (curriculum radius); never under the tips if the object is tall enough to hit them
            ang, rr = r.uniform(0, 2 * np.pi), self.spawn_r * np.sqrt(r.uniform())
            xy = c[:2] + rr * np.array([np.cos(ang), np.sin(ang)])
            if not tall or np.linalg.norm(xy - c[:2]) > max(aabb) + 0.012: break
        quat = [1, 0, 0, 0]
        if t == "pill":
            a = r.uniform(0, np.pi); quat = [np.cos(np.pi / 4), np.sin(np.pi / 4) * np.cos(a), np.sin(np.pi / 4) * np.sin(a), 0]
        elif t in ("cube", "cylinder"):
            a = r.uniform(0, np.pi); quat = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        d.qpos[qa:qa + 7] = [xy[0], xy[1], scene.TABLE_Z + rest + 0.0005, *quat]
        self.obj, self.obj_rest, self.obj_size = t, scene.TABLE_Z + rest, np.array(aabb)
        self.obj_params = dict(t=t, size=np.array(size, float), aabb=np.array(aabb, float), mass=M, inertia=np.array(I(M), float), fr=fr,
                               cs_fr=[float(m.geom_friction[self.cs[n][3], 0]) for n in self.cs], rest=scene.TABLE_Z + rest)

    def snapshot(self):
        d = self.d
        return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), wrist_tgt=self.wrist_tgt.copy(), obj=dict(self.obj_params))

    def restore(self, s):
        m, d = self.m, self.d; P = s["obj"]; t = P["t"]
        for k, (b, qa, da, g) in self.objs.items(): m.body_gravcomp[b] = 1.0
        b, qa, da, g = self.objs[t]; m.body_gravcomp[b] = 0.0
        m.geom_size[g] = P["size"]; m.geom_aabb[g] = np.r_[0, 0, 0, P["aabb"]]; m.geom_rbound[g] = np.linalg.norm(P["aabb"])
        m.body_mass[b] = P["mass"]; m.body_inertia[b] = P["inertia"]; m.geom_friction[g, 0] = P["fr"]
        for n, f in zip(self.cs, P["cs_fr"]): m.geom_friction[self.cs[n][3], 0] = f
        mujoco.mj_setConst(m, self.d_scratch)
        d.qpos[:] = s["qpos"]; d.qvel[:] = s["qvel"]; d.ctrl[:] = s["ctrl"]; mujoco.mj_forward(m, d)
        self.obj, self.obj_rest, self.obj_size, self.obj_params = t, P["rest"], P["aabb"], dict(P)
        self.wrist_tgt = s["wrist_tgt"].copy()

    # ---------------- API
    def reset(self):
        if self.start_pool is not None and self.rng.uniform() < self.p_start_pool:
            return self._reset_from(self.start_pool[self.rng.integers(len(self.start_pool))])
        return self._reset_fresh()

    def _reset_from(self, snap):
        mujoco.mj_resetData(self.m, self.d); self.restore(snap)
        if self.obj not in self.obj_types: return self._reset_fresh()
        self.prev_a = np.zeros(self.act_dim)
        self.nbad = self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.t = 0; self.hold = 0; self.was_lifted = False; self.success = False; self.prev_air = False
        self.ep = dict(ret=0.0, max_lift=0.0, fmax=0.0, f_tip_mean=[], drop_cs=False, drop_obj=False, from_pool=True)
        return self._obs_teacher()

    def _reset_fresh(self):
        m, d, G = self.m, self.d, self.G
        mujoco.mj_resetData(m, d)
        wh = self.wrist_home + self.rng.uniform([-0.04, -0.04, -0.02, -0.15, -0.15, -0.15], [0.04, 0.04, 0.03, 0.15, 0.15, 0.15])
        d.qpos[self.wq] = wh; d.ctrl[self.wu] = wh
        d.qpos[self.hq] = G["q_hand"]; d.ctrl[self.hu] = G["ctrl_hand"]
        mujoco.mj_kinematics(m, d)
        R, o = self.hand_frame()
        for n in self.cs:
            _, qa, da, _ = self.cs[n]; q = np.zeros(4); mujoco.mju_mat2Quat(q, (R @ G[n + "_mat"]).flatten())
            d.qpos[qa:qa + 3] = o + R @ G[n + "_pos"]; d.qpos[qa + 3:qa + 7] = q
        mujoco.mj_kinematics(m, d)
        self.set_object(self.rng.choice(self.obj_types, p=self.obj_p))
        for _ in range(int(0.1 / m.opt.timestep)): mujoco.mj_step(m, d)
        self.wrist_tgt = d.ctrl[self.wu].copy(); self.prev_a = np.zeros(self.act_dim)
        self.nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.t = 0; self.hold = 0; self.max_h = 0.0; self.was_lifted = False; self.success = False; self.prev_air = False
        self.ep = dict(ret=0.0, max_lift=0.0, fmax=0.0, f_tip_mean=[], drop_cs=False, drop_obj=False)
        return self._obs_teacher()

    def step(self, a):
        m, d = self.m, self.d; a = np.clip(a, -1, 1)
        self.wrist_tgt[:3] += 0.008 * a[:3]; self.wrist_tgt[3:] += 0.04 * a[3:6]
        lo = self.wrist_home + np.array([-0.15, -0.15, -0.12, -0.5, -0.5, -0.5]); hi = self.wrist_home + np.array([0.15, 0.15, 0.12, 0.5, 0.5, 0.5])
        self.wrist_tgt = np.clip(self.wrist_tgt, lo, hi)
        d.ctrl[self.wu] = self.wrist_tgt
        # fingers: absolute targets around the synthesised grip, scaled by the human prior's per-joint spread
        if self.hand == "open": qf = self.G["ctrl_hand"] + 1.2 * self.prior_sd * a[6:]
        else: qf = self.G["ctrl_hand"] + a[6] * self.syn             # fixed fingers: one open/close synergy
        d.ctrl[self.hu] = np.clip(qf, m.actuator_ctrlrange[self.hu, 0], m.actuator_ctrlrange[self.hu, 1])
        for _ in range(self.n_sub): mujoco.mj_step(m, d)
        self.t += 1
        nbad = self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        if nbad > self.nbad or not np.isfinite(d.qpos).all():     # numerical blow-up: end episode, no reward signal
            self.nbad = nbad
            return self._obs_teacher_safe(), 0.0, True, dict(ret=self.ep["ret"], success=0.0, max_lift=self.ep["max_lift"], drop_cs=0.0, drop_obj=0.0,
                                                           fmax=self.ep["fmax"], f_pinch=0.0, len=self.t, obj=self.obj, timeout=0.0, size=float(max(self.obj_size)), unstable=1.0,
                                                           from_pool=float(self.ep.get("from_pool", False)))
        op = d.xpos[self.objs[self.obj][0]]; ov = np.linalg.norm(d.cvel[self.objs[self.obj][0]][3:])
        if ov > 3.0 or op[2] - self.obj_rest > 0.4 or np.linalg.norm(op[:2] - 0.5 * (self.tips()[0][:2] + self.tips()[1][:2])) > 0.4:   # object launched: contact blow-up BADQACC misses
            return self._obs_teacher_safe(), 0.0, True, dict(ret=self.ep["ret"], success=0.0, max_lift=self.ep["max_lift"], drop_cs=0.0, drop_obj=0.0,
                                                           fmax=self.ep["fmax"], f_pinch=0.0, len=self.t, obj=self.obj, timeout=0.0, size=float(max(self.obj_size)), unstable=1.0,
                                                           from_pool=float(self.ep.get("from_pool", False)))
        r, done, info = self._reward(a)
        self.prev_a = a
        return self._obs_teacher(), r, done, info

    def _reward(self, a):
        d = self.d; ob = self.objs[self.obj][0]
        tu, tl = self.tips(); mid = 0.5 * (tu + tl); op = d.xpos[ob]
        f = self.contact_forces(); fu, fl = f[0], f[1]
        h = op[2] - self.obj_rest
        dist = np.linalg.norm(mid - op)
        pinched, cosn = self.antipodal(f)
        airborne = pinched and f[3] < 1e-6 and h > 0.003          # object carried by the chopsticks alone
        offs = self.stick_offsets()
        cs_drop = offs.max() > 0.03 or not np.isfinite(d.qpos).all()
        v_obj = np.linalg.norm(d.cvel[ob][3:5])
        r = 0.0
        r += 0.5 * (1 - np.tanh(15 * dist))                                     # reach: tip midpoint -> object
        r += 0.15 * (fu > F_MIN) + 0.15 * (fl > F_MIN)                          # each stick touching the object (small)
        if fu > F_MIN and fl > F_MIN: r += 0.5 * np.clip(-cosn, 0, 1)           # shaping toward opposing contact normals
        r += 1.0 * pinched                                                      # antipodal pinch
        if pinched: r += 2.0 * np.clip(h, 0, LIFT_H) / LIFT_H                   # lift while pinched ...
        if airborne: r += 2.0 + 8.0 * np.clip(h, 0, 0.08) / LIFT_H             # ... much more once the table no longer supports it (keeps paying up to 8 cm)
        if airborne and h >= self.lift_target: r += 3.0                         # at/above the current target height
        r -= 0.3 * max(0.0, max(fu, fl) - F_MAX)                                # don't crush / over-squeeze
        r -= 0.5 * (f[2] > 0.0)                                                 # no touching the object with the hand itself
        r -= 0.05 * min(f[4], 10.0)                                             # jamming the tips into the table
        r -= 0.5 * (f[5] > 0) + 0.2 * min(f[5], 10.0)                           # chopstick shafts lying on the table
        pitch = self.stick_pitch()
        r -= 2.0 * float(np.sum(np.clip(np.radians(25) - pitch, 0, None)))     # keep sticks tipped down >= 25 deg like a human grip
        r -= 0.5 * min(v_obj, 1.0) * (not pinched)                              # shoving / rolling the object around
        r -= 3.0 * max(0.0, offs.max() - 0.008)                                 # keep chopsticks seated in the grip
        dq = d.qpos[self.hq] - (self.prior_mu if self.grip == "current" else self.G["q_hand"])   # textbook arms: centred on their own grip
        r -= 0.003 * float(dq @ self.prior_icov @ dq)                           # human video prior (Mahalanobis)
        r -= 0.02 * float(np.sum((a - self.prev_a) ** 2))                       # smooth actions
        if self.prev_air and not pinched and h > 0.005: r -= self.slip_pen      # was carried last step, now loose in the air
        self.prev_air = bool(airborne)
        if airborne and h > 0.01: self.was_lifted = True
        obj_drop = self.was_lifted and (not pinched) and h < 0.005
        if h >= self.lift_target and airborne and not cs_drop: self.hold += 1
        elif h < self.lift_target - 0.01 or not pinched: self.hold = 0
        done = False
        if cs_drop: r -= 20; done = True
        if obj_drop: r -= self.drop_pen; done = True
        if self.hold >= HOLD_STEPS: r += 50 + 16.0 * (EP_LEN - self.t); done = True; self.success = True   # pay out the steps it forgoes, so finishing early beats loitering
        timeout = self.t >= EP_LEN and not (cs_drop or obj_drop or self.success)
        if self.t >= EP_LEN: done = True
        E = self.ep; E["ret"] += r; E["max_lift"] = max(E["max_lift"], h if airborne else 0.0); E["fmax"] = max(E["fmax"], fu, fl)
        if pinched: E["f_tip_mean"].append(0.5 * (fu + fl))
        E["drop_cs"] |= cs_drop; E["drop_obj"] |= obj_drop
        E["pinch_steps"] = E.get("pinch_steps", 0) + int(pinched)
        info = {}
        if done:
            info = dict(ret=E["ret"], success=float(self.success), max_lift=E["max_lift"], drop_cs=float(E["drop_cs"]), drop_obj=float(E["drop_obj"]),
                        fmax=E["fmax"], f_pinch=float(np.mean(E["f_tip_mean"])) if E["f_tip_mean"] else 0.0, len=self.t, obj=self.obj,
                        timeout=float(timeout), size=float(max(self.obj_size)), unstable=0.0, pinch_frac=E["pinch_steps"] / self.t,
                        from_pool=float(E.get("from_pool", False)))
        return r, done, info

    def _obs_teacher_safe(self):
        try: o = self._obs_teacher()
        except Exception: o = np.zeros(self.obs_dim)
        return np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)

    def proprio(self):
        d = self.d
        return np.concatenate([d.qpos[self.wq] - self.wrist_home, 0.1 * d.qvel[self.wv], d.qpos[self.hq], 0.05 * d.qvel[self.hv], self.wrist_tgt - self.wrist_home, self.prev_a])

    def _obs_teacher(self, dummy=False):
        if dummy:
            self.wrist_tgt = np.zeros(6); self.prev_a = np.zeros(self.act_dim); self.obj = "cube"; self.obj_size = np.zeros(3); self.obj_rest = 0
            mujoco.mj_forward(self.m, self.d)
        d = self.d; R, o = self.hand_frame(); ob = self.objs[self.obj][0]
        H = lambda p: (p - o) @ R
        tu, tl = self.tips(); op = d.xpos[ob]
        cs = []
        for n in self.cs:
            b = self.cs[n][0]; cs += [H(d.xpos[b]) - self.G[n + "_pos"], (R.T @ d.xmat[b].reshape(3, 3))[:, 2]]
        f = self.contact_forces() if not dummy else np.zeros(6)
        onehot = np.eye(4)[scene.OBJ_TYPES.index(self.obj)]
        return np.concatenate([self.proprio(), H(tu), H(tl), H(op), op - 0.5 * (tu + tl), op - tu, op - tl, [op[2] - self.obj_rest],
                               d.xmat[ob].reshape(3, 3)[:, :2].flatten(), 0.1 * d.cvel[ob], *cs, np.tanh(f), self.stick_pitch(), self.obj_size * 50, onehot])

    def render_cams(self):
        out = []
        for c in self.cam_ids:
            self.renderer.update_scene(self.d, camera=c); out.append(self.renderer.render())
        return np.stack(out)   # (4, H, W, 3) uint8


if __name__ == "__main__":
    import time
    e = ChopstickEnv(render=True); o = e.reset(); print("obs", o.shape, "act", e.act_dim)
    t = time.time(); n = 0; rets = []
    for ep in range(4):
        e.reset(); done = False
        while not done:
            o, r, done, info = e.step(np.random.uniform(-0.3, 0.3, 26) * 0); n += 1
        print(info)
    print(f"{n / (time.time() - t):.1f} ctrl steps/s ({n * e.n_sub / (time.time() - t):.0f} sim steps/s)")
    import cv2
    ims = e.render_cams(); cv2.imwrite(os.path.join(scene.ROOT, "data/viz/cams.png"), np.hstack(list(ims))[:, :, ::-1])
