"""Chopstick sorting: objects of mixed types start in a source bowl; the hand (holding the chopsticks in the CEM grip, as in
ChopstickEnv) must pick the marked object with the chopsticks, carry it over the bowl of its type and release it there.

Rule: only the chopsticks may touch objects. Any hand/finger contact with any object ends the episode with a penalty.

Scene (added to scene.build): 1 source bowl at the chopstick tips' rest projection, 3 target bowls (one per class, coloured
like the class) on an arc around it; target positions are permuted and jittered every episode, so the policy must read the
target bowl from the observation rather than memorise it.
  classes: cube -> red bowl, sphere -> blue bowl, pill -> green bowl

Curriculum (`level`): 0 = only the target object in the source bowl; 1 = +1 distractor; 2 = +2 distractors (all three classes
mixed). Episodes use the current level 70% of the time, an easier one otherwise.

Success: the object rests inside its bowl (inside the inner radius, below the rim), released (neither stick pushing it),
nearly still, for SETTLE steps, chopsticks still seated in the grip.

Observation = the 142-D ChopstickEnv teacher observation (same layout, lift measured from the source-bowl floor) followed by
20 sort-specific dims (see _obs_sort), so a 142-D teacher can warm-start by zero-padding its input layer.
"""
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(__file__))
import scene, env as E

CLASSES = ["cube", "sphere", "pill"]
CLASS_RGBA = {"cube": (0.85, 0.22, 0.18, 1), "sphere": (0.2, 0.45, 0.9, 1), "pill": (0.25, 0.72, 0.3, 1)}
BOWL_TINT = {k: tuple(0.55 * np.array(v[:3]) + 0.4) + (1,) for k, v in CLASS_RGBA.items()}
SRC_RGBA = (0.92, 0.9, 0.86, 1)
R_SRC, R_TGT = 0.045, 0.038        # inner radii (m)
WALL_H, WALL_T, FLOOR_T = 0.012, 0.003, 0.004
N_SEG = 16
SLOTS = np.array([[-0.105, 0.0], [0.105, 0.0], [0.0, 0.095]])   # target-bowl offsets from the source bowl (left, right, far)
EP_LEN = 300                       # 12 s
SETTLE = 10                        # 0.4 s at rest inside the target bowl


def add_bowl(spec, name, r_in, rgba):
    """Mocap (kinematic) bowl: floor disc + N_SEG wall boxes. Body origin = table surface at the bowl centre."""
    b = spec.worldbody.add_body(name=name, mocap=True, pos=[2, -2, 0])
    kw = dict(friction=[0.6, 0.005, 0.0001], condim=4, solref=[0.003, 1], solimp=[0.95, 0.99, 0.0005, 0.5, 2], rgba=rgba)
    b.add_geom(name=name + "_floor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r_in + WALL_T, FLOOR_T / 2, 0], pos=[0, 0, FLOOR_T / 2], **kw)
    rc = r_in + WALL_T / 2; hl = (r_in + WALL_T) * np.tan(np.pi / N_SEG) * 1.08
    for k in range(N_SEG):
        a = 2 * np.pi * k / N_SEG
        b.add_geom(name=f"{name}_w{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WALL_T / 2, hl, WALL_H / 2],
                   pos=[rc * np.cos(a), rc * np.sin(a), WALL_H / 2], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], **kw)
    return b


class SortEnv(E.ChopstickEnv):
    def __init__(self, seed=0, render=False, img=64, grip="current", pretty=False, level=0, **_):
        self.level = level
        super().__init__(seed=seed, render=render, img=img, obj_types=list(CLASSES), grip=grip, hand="open", obj_set="small", pretty=pretty)
        m = self.m
        self.bowls = ["bowl_src"] + ["bowl_" + c for c in CLASSES]
        self.bowl_mocap = {b: m.body_mocapid[m.body(b).id] for b in self.bowls}
        self.bowl_r = {b: (R_SRC if b == "bowl_src" else R_TGT) for b in self.bowls}
        self.bowl_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("bowl_")}
        self.support = self.bowl_geoms | {self.table}
        for c in CLASSES: m.geom_rgba[self.objs[c][3]] = CLASS_RGBA[c]
        self.obj_geoms = {self.objs[t][3] for t in scene.OBJ_TYPES}
        self.distract = []
        self.obs_dim = len(self._obs_teacher(dummy=True))

    def build_spec(self, pretty):
        spec = scene.build(pretty=pretty)
        add_bowl(spec, "bowl_src", R_SRC, SRC_RGBA)
        for c in CLASSES: add_bowl(spec, "bowl_" + c, R_TGT, BOWL_TINT[c])
        return spec

    # ---------------- geometry helpers
    def bowl_xy(self, b): return self.d.mocap_pos[self.bowl_mocap[b]][:2]

    def inside(self, b, p, rest):
        """object centre p (world) is within the bowl's inner radius and its bottom below the rim"""
        return np.linalg.norm(p[:2] - self.bowl_xy(b)) < self.bowl_r[b] - 0.002 and p[2] - rest < scene.TABLE_Z + WALL_H - 0.002

    def contact_forces(self):
        """as ChopstickEnv, with bowls (and distractors) counting as support/table; also self.f_hand_any: hand on any object."""
        d, m = self.d, self.m; og = self.objs[self.obj][3]; f = np.zeros(6); c6 = np.zeros(6)
        ug, lg = self.cs["cs_upper"][3], self.cs["cs_lower"][3]
        sup = self.support | {self.objs[k][3] for k in self.distract}
        self.n_up = np.zeros(3); self.n_lo = np.zeros(3); self.f_hand_any = 0.0
        for i in range(d.ncon):
            c = d.contact[i]; a, b = c.geom1, c.geom2; pair = {a, b}
            hand_obj = (pair & self.hand_geoms) and (pair & self.obj_geoms)
            if og in pair or (pair & {ug, lg} and pair & self.support) or hand_obj:
                mujoco.mj_contactForce(m, d, i, c6); fn = abs(c6[0])
                if hand_obj: self.f_hand_any += fn
                n = c.frame[:3] * (1.0 if b == og else -1.0)
                if pair == {og, ug}: f[0] += fn; self.n_up += fn * n
                elif pair == {og, lg}: f[1] += fn; self.n_lo += fn * n
                elif og in pair and (pair & self.hand_geoms): f[2] += fn
                elif og in pair and (pair & sup): f[3] += fn
                elif pair & {ug, lg} and pair & self.support:
                    tip = d.site("cs_upper_tip" if ug in pair else "cs_lower_tip").xpos
                    if np.linalg.norm(c.pos - tip) < 0.03: f[4] += fn
                    else: f[5] += fn
        return f

    # ---------------- reset
    def _place_bowls(self, c):
        """source bowl centred at c (xy); target bowls on SLOTS, permuted and jittered"""
        d, r = self.d, self.rng
        d.mocap_pos[self.bowl_mocap["bowl_src"]] = [c[0], c[1], scene.TABLE_Z]
        perm = r.permutation(3)
        for k, cl in enumerate(CLASSES):
            xy = c + SLOTS[perm[k]] + r.uniform(-0.012, 0.012, 2)
            d.mocap_pos[self.bowl_mocap["bowl_" + cl]] = [xy[0], xy[1], scene.TABLE_Z]

    def _sample_level(self):
        if self.level == 0 or self.rng.uniform() < 0.7: return self.level
        return int(self.rng.integers(0, self.level))

    def _reset_fresh(self):
        m, d, G = self.m, self.d, self.G
        mujoco.mj_resetData(m, d)
        wh = self.wrist_home + self.rng.uniform([-0.03, -0.03, -0.01, -0.12, -0.12, -0.12], [0.03, 0.03, 0.03, 0.12, 0.12, 0.12])
        d.qpos[self.wq] = wh; d.ctrl[self.wu] = wh
        d.qpos[self.hq] = G["q_hand"]; d.ctrl[self.hu] = G["ctrl_hand"]
        mujoco.mj_kinematics(m, d)
        R, o = self.hand_frame()
        for n in self.cs:
            _, qa, da, _ = self.cs[n]; q = np.zeros(4); mujoco.mju_mat2Quat(q, (R @ G[n + "_mat"]).flatten())
            d.qpos[qa:qa + 3] = o + R @ G[n + "_pos"]; d.qpos[qa + 3:qa + 7] = q
        mujoco.mj_kinematics(m, d)
        tu, tl = self.tips(); c = 0.5 * (tu + tl)[:2] + self.rng.uniform(-0.01, 0.01, 2)
        self._place_bowls(c)
        lvl = self._sample_level(); self.ep_level = lvl
        target = self.rng.choice(CLASSES)
        others = [k for k in CLASSES if k != target]; self.rng.shuffle(others); self.distract = others[:lvl]
        # sample sizes: set_object parks everything but the object it sets, so record distractor params first
        params = []
        for k in self.distract:
            super().set_object(k); params.append(dict(self.obj_params))
        super().set_object(target)
        P0 = dict(self.obj_params)
        for P in params:      # bring the distractors back (set_object parked them)
            b, qa, da, g = self.objs[P["t"]]; m.body_gravcomp[b] = 0.0
            m.geom_size[g] = P["size"]; m.geom_aabb[g] = np.r_[0, 0, 0, P["aabb"]]; m.geom_rbound[g] = np.linalg.norm(P["aabb"])
            m.body_mass[b] = P["mass"]; m.body_inertia[b] = P["inertia"]; m.geom_friction[g, 0] = P["fr"]
        mujoco.mj_setConst(m, self.d_scratch)
        # positions inside the source bowl, non-overlapping
        floor = scene.TABLE_Z + FLOOR_T; placed = []
        for P in [P0] + params:
            rad = float(np.max(P["aabb"][:2])) if P["t"] != "pill" else float(P["aabb"][2])
            lim = (R_SRC - rad - 0.003) * (0.6 if self.ep_level == 0 else 1.0)   # level 0: away from the wall
            for _ in range(100):
                xy = c + lim * np.sqrt(self.rng.uniform()) * np.array([np.cos(a := self.rng.uniform(0, 2 * np.pi)), np.sin(a)])
                if all(np.linalg.norm(xy - q) > rad + rq + 0.004 for q, rq in placed): break
            placed.append((xy, rad))
            b, qa, da, g = self.objs[P["t"]]
            d.qpos[qa:qa + 3] = [xy[0], xy[1], floor + P["rest"] - scene.TABLE_Z + 0.001]; d.qvel[da:da + 6] = 0
        self.obj_rest = floor + P0["rest"] - scene.TABLE_Z; self.obj_rest_h = P0["rest"] - scene.TABLE_Z
        self.obj_params["rest"] = self.obj_rest
        self.target_bowl = "bowl_" + target
        for _ in range(int(0.2 / m.opt.timestep)): mujoco.mj_step(m, d)
        self.wrist_tgt = d.ctrl[self.wu].copy(); self.prev_a = np.zeros(self.act_dim)
        self.nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.t = 0; self.hold = 0; self.success = False; self.prev_air = False; self.was_lifted = False
        self.cleared = False; self.carried_over = False; self.settle = 0; self.wrong_n = 0; self.min_dxy = 1.0; self.prev_dxy = None; self.prev_clear = None; self.t_over = 0
        self.ep = dict(ret=0.0, max_lift=0.0, fmax=0.0, f_tip_mean=[], drop_cs=False, drop_obj=False, cleared=False, over=False,
                       released_in=False, wrong=False, flicked=False, hand_touch=False, back_in_src=0)
        return self._obs_teacher()

    # ---------------- scripted carry/place scaffold (v4): the policy's action is a residual on a simple controller
    # that, once the object is lifted clear of the rim, carries it ~3 cm above the rim to its bowl, lowers it to ~1 cm above
    # the bowl floor and opens the sticks along the grip's open/close synergy. Pure RL (v1-v3) lifted well but never learned
    # to lower and let go; this controller alone sorts ~55-60% of objects that start right over the bowl.
    assist = 0.0
    help = 1.0          # v5: strength of the scripted controller (1 = v4 scaffold, 0 = pure policy), lowered as the policy improves
    _u_open = None

    def _scaffold(self, a):
        if self.assist <= 0 or self.help <= 0 or not self.cleared: return a
        h = float(self.help)
        if self._u_open is None: self._u_open = np.load(os.path.join(scene.ROOT, "data/prior/synergy_current.npy"))
        op = self.d.xpos[self.objs[self.obj][0]]; tb = self.bowl_xy(self.target_bowl)
        bottom = op[2] - self.obj_rest_h; dxy = np.linalg.norm(op[:2] - tb)
        base = np.zeros_like(a); w = 0.0
        base[:2] = np.clip((tb - op[:2]) / 0.008 * 0.5, -0.5, 0.5)
        if dxy > 0.012 and not self.carried_over:
            base[2] = np.clip((scene.TABLE_Z + WALL_H + 0.03 - bottom) / 0.008 * 0.5, -0.5, 0.5)
        else:
            goal = scene.TABLE_Z + FLOOR_T + 0.01
            base[2] = np.clip((goal - bottom) / 0.008 * 0.5, -0.5, 0.5)
            self.t_over = getattr(self, "t_over", 0) + 1
            if bottom - goal < 0.004 or self.t_over > 40: w = 1.0
        out = a.copy(); out[:3] = h * base[:3] + (h * self.assist + 1 - h) * a[:3]   # wrist translation: controller + learned residual
        out[6:] = (1 - h * w) * a[6:] + h * w * self._u_open                     # fingers: policy, except while releasing (blended by help)
        return np.clip(out, -1, 1)

    def step(self, a):
        if self.assist > 0 and not self.cleared: self.t_over = 0
        return super().step(self._scaffold(np.clip(a, -1, 1)))

    # ---------------- mid-carry starts (v3): episodes begin with the object already held clear of the rim, somewhere on a
    # carry toward its bowl (states harvested by sort_harvest.py), so lowering + releasing get practised every episode.
    p_carry = 0.0
    carry_pool = None

    def snapshot_sort(self):
        s = self.snapshot(); d = self.d
        s.update(mocap=d.mocap_pos.copy(), target_bowl=self.target_bowl, obj_rest_h=self.obj_rest_h, carried_over=self.carried_over)
        return s

    def _reset_carry(self, s):
        mujoco.mj_resetData(self.m, self.d); self.d.mocap_pos[:] = s["mocap"]; self.restore(s)
        d = self.d
        self.target_bowl, self.obj_rest_h, self.distract, self.ep_level = s["target_bowl"], s["obj_rest_h"], [], 0
        self.prev_a = np.zeros(self.act_dim); self.nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.t = 0; self.hold = 0; self.success = False; self.prev_air = True; self.was_lifted = True
        self.cleared = True; self.carried_over = bool(s["carried_over"]); self.settle = 0; self.wrong_n = 0
        self.min_dxy = 1.0; self.prev_dxy = None; self.prev_clear = None; self.t_over = 0
        self.ep = dict(ret=0.0, max_lift=0.0, fmax=0.0, f_tip_mean=[], drop_cs=False, drop_obj=False, cleared=True, over=False,
                       released_in=False, wrong=False, flicked=False, hand_touch=False, back_in_src=0, from_pool=True)
        return self._obs_teacher()

    def reset(self):
        if self.p_carry > 0 and self.carry_pool is None:
            import pickle; self.carry_pool = pickle.load(open(os.path.join(scene.ROOT, "data/sort_carry_states.pkl"), "rb"))
        if self.p_carry > 0 and self.rng.uniform() < self.p_carry:
            return self._reset_carry(self.carry_pool[self.rng.integers(len(self.carry_pool))])
        return self._reset_fresh()

    # ---------------- reward
    def _reward(self, a):
        d = self.d; ob = self.objs[self.obj][0]
        tu, tl = self.tips(); mid = 0.5 * (tu + tl); op = d.xpos[ob].copy()
        f = self.contact_forces(); fu, fl = f[0], f[1]
        h = op[2] - self.obj_rest                                    # height above resting on the source-bowl floor
        bottom = op[2] - self.obj_rest_h                             # object bottom (approx.)
        clear = bottom - (scene.TABLE_Z + WALL_H)                    # > 0: above every rim
        dist = np.linalg.norm(mid - op)
        pinched, cosn = self.antipodal(f)
        airborne = pinched and f[3] < 1e-6 and h > 0.003
        tb = self.bowl_xy(self.target_bowl); dxy = np.linalg.norm(op[:2] - tb)
        offs = self.stick_offsets(); cs_drop = offs.max() > 0.03 or not np.isfinite(d.qpos).all()
        v_obj = np.linalg.norm(d.cvel[ob][3:])
        in_tgt = self.inside(self.target_bowl, op, self.obj_rest_h)
        in_src = self.inside("bowl_src", op, self.obj_rest_h)
        in_wrong = any(self.inside(b, op, self.obj_rest_h) for b in self.bowls[1:] if b != self.target_bowl)
        if airborne and clear > 0.004: self.cleared = True
        r = 0.0
        if not self.cleared:                                                     # --- pick (as ChopstickEnv, lift to clear the rim)
            r += 0.5 * (1 - np.tanh(15 * dist))
            r += 0.15 * (fu > F_MIN) + 0.15 * (fl > F_MIN)
            if fu > F_MIN and fl > F_MIN: r += 0.5 * np.clip(-cosn, 0, 1)
            r += 1.0 * pinched
            if pinched: r += 2.0 * np.clip(clear + WALL_H, 0, WALL_H + 0.01) / (WALL_H + 0.01)
            if airborne: r += 2.0
            r -= 0.5 * min(v_obj, 1.0) * (not pinched)                          # shoving / rolling it around in the bowl
        else:                                                                    # --- carry + place
            # v2: v1 lifted to ~22 cm (the v6 habit) and hovered, often right over the target bowl, never lowering or releasing:
            # the flat airborne bonus paid more for hovering than the release did. Now: small hold bonus, travel potential,
            # a height cap that tightens over the bowl, and pay for lowering + opening the sticks once over it.
            if airborne:
                r += 1.0 + 2.0 * float(np.clip(1 - dxy / 0.15, 0, 1))                  # carried by the sticks, toward the target bowl
                if self.prev_dxy is not None: r += 40.0 * (self.prev_dxy - dxy)  # progress toward the bowl (potential-style)
                h_cap = 0.05 if dxy > R_TGT else 0.02                            # carry low; lower further once over the bowl
                r -= 8.0 * max(0.0, clear - h_cap)
                if dxy < R_TGT - 0.01: self.carried_over = True
            if self.carried_over and dxy < R_TGT:
                if self.prev_clear is not None: r += 30.0 * (self.prev_clear - clear)  # descending over the bowl
                r += 1.5 * float(np.clip(1 - (fu + fl) / (2 * F_MIN + 1e-6), 0, 1)) * (clear < 0.03)   # easing off the pinch low over the bowl
            self.prev_clear = clear if self.carried_over else None
            if in_tgt and not pinched and self.carried_over: r += 8.0            # released inside the right bowl
            self.prev_dxy = dxy if airborne else None
            self.min_dxy = min(self.min_dxy, dxy)
        r -= 0.3 * max(0.0, max(fu, fl) - E.F_MAX)
        r -= 0.05 * min(f[4], 10.0)
        r -= 0.3 * (f[5] > 0) + 0.1 * min(f[5], 10.0)
        pitch = self.stick_pitch()
        r -= 2.0 * float(np.sum(np.clip(np.radians(25) - pitch, 0, None)))
        r -= 10.0 * max(0.0, offs.max() - 0.008)                                # long episodes: slow slip out of the grip is the main failure
        dq = d.qpos[self.hq] - self.prior_mu
        r -= 0.003 * float(dq @ self.prior_icov @ dq)
        r -= 0.02 * float(np.sum((a - self.prev_a) ** 2))
        hand_touch = self.f_hand_any > 0.02
        # events
        done = False; E_ = self.ep
        if self.cleared and not pinched and in_src and v_obj < 0.1:            # fell back into the source bowl: retry
            self.cleared = False; self.carried_over = False; r -= 3.0; E_["back_in_src"] += 1
        on_table = (not pinched) and op[2] < scene.TABLE_Z + self.obj_rest_h + 0.004 and not any(
            np.linalg.norm(op[:2] - self.bowl_xy(b)) < self.bowl_r[b] + WALL_T + 0.003 for b in self.bowls)
        if in_wrong and not pinched and v_obj < 0.05: self.wrong_n += 1
        else: self.wrong_n = 0
        if in_tgt and self.carried_over and not pinched and fu < F_MIN and fl < F_MIN and v_obj < 0.05: self.settle += 1
        else: self.settle = 0
        E_["max_lift"] = max(E_["max_lift"], h if airborne else 0.0); E_["fmax"] = max(E_["fmax"], fu, fl)
        if pinched: E_["f_tip_mean"].append(0.5 * (fu + fl))
        E_["pinch_steps"] = E_.get("pinch_steps", 0) + int(pinched)
        E_["cleared"] |= self.cleared; E_["over"] |= self.carried_over; E_["released_in"] |= bool(in_tgt and not pinched and self.carried_over)
        if cs_drop: r -= 20; done = True; E_["drop_cs"] = True
        elif hand_touch: r -= 10; done = True; E_["hand_touch"] = True
        elif on_table: r -= 15; done = True; E_["drop_obj"] = True
        elif self.wrong_n >= 5: r -= 15; done = True; E_["wrong"] = True
        elif in_tgt and not self.carried_over and not pinched and v_obj < 0.05: r -= 5; done = True; E_["flicked"] = True   # got there without being carried
        elif self.settle >= SETTLE: r += 50 + 16.0 * (EP_LEN - self.t); done = True; self.success = True
        timeout = self.t >= EP_LEN and not done
        if self.t >= EP_LEN: done = True
        E_["ret"] += r
        info = {}
        if done:
            info = dict(ret=E_["ret"], success=float(self.success), max_lift=E_["max_lift"], drop_cs=float(E_["drop_cs"]), drop_obj=float(E_["drop_obj"]),
                        fmax=E_["fmax"], f_pinch=float(np.mean(E_["f_tip_mean"])) if E_["f_tip_mean"] else 0.0, len=self.t, obj=self.obj,
                        timeout=float(timeout), size=float(max(self.obj_size)), unstable=0.0, pinch_frac=E_["pinch_steps"] / self.t, from_pool=float(E_.get("from_pool", False)),
                        level=self.ep_level, n_obj=1 + len(self.distract), cleared=float(E_["cleared"]), over=float(E_["over"]),
                        released_in=float(E_["released_in"]), wrong=float(E_["wrong"]), flicked=float(E_["flicked"]), hand_touch=float(E_["hand_touch"]),
                        back_in_src=E_["back_in_src"], min_dxy_cm=100 * self.min_dxy if E_["cleared"] else float("nan"))
        return r, done, info

    # ---------------- observation
    def _obs_sort(self, dummy=False):
        """20 dims: target bowl centre (hand frame) 3 | object - target bowl centre (world) 3 | source bowl centre (hand frame) 3 |
        [in target bowl, cleared the rim, carried over target] 3 | 2 distractor slots x [object - tip midpoint (world) 3, present 1] 8"""
        if dummy: return np.zeros(20)
        d = self.d; R, o = self.hand_frame(); H = lambda p: (p - o) @ R
        tb = np.r_[self.bowl_xy(self.target_bowl), scene.TABLE_Z + WALL_H]; sb = np.r_[self.bowl_xy("bowl_src"), scene.TABLE_Z + WALL_H]
        op = d.xpos[self.objs[self.obj][0]]; tu, tl = self.tips(); mid = 0.5 * (tu + tl)
        ds = []
        for k in range(2):
            if k < len(self.distract): ds += [d.xpos[self.objs[self.distract[k]][0]] - mid, [1.0]]
            else: ds += [np.zeros(3), [0.0]]
        flags = [float(self.inside(self.target_bowl, op, self.obj_rest_h)), float(self.cleared), float(self.carried_over)]
        return np.concatenate([H(tb), op - tb, H(sb), flags, *ds])

    def _obs_teacher(self, dummy=False):
        base = super()._obs_teacher(dummy=dummy)
        if dummy: self.distract = []
        return np.concatenate([base, self._obs_sort(dummy)])


F_MIN = E.F_MIN

if __name__ == "__main__":
    import time
    e = SortEnv(seed=0, level=2); o = e.reset(); print("obs", o.shape, "act", e.act_dim)
    t = time.time(); n = 0
    for ep in range(4):
        e.reset(); done = False
        while not done:
            o, r, done, info = e.step(np.zeros(26)); n += 1
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
    print(f"{n / (time.time() - t):.1f} ctrl steps/s")
