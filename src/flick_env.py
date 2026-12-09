"""Velocity-commanded flick skill for the Wuji hand: 'launch this object with velocity v_cmd'.
Tasks: 'carrom' (striker sliding on a powdered board) and 'football' (folded paper triangle standing on edge, flicked into the air).
Rules: the wrist may only aim (slow moves); the speed has to come from a finger flick, and a long push is penalised (carrom foul).
A game-level planner chooses v_cmd (ghost-ball aim for pocketing, a launch table for field goals)."""
import os, numpy as np, mujoco
import flick_scene as FS

DT_CTRL = 0.01            # 100 Hz: a flick lasts ~40 ms
EP_LEN = 60               # 0.6 s to aim and flick
TASKS = ["carrom", "football"]


class FlickEnv:
    def __init__(self, seed=0, tasks=TASKS, render=False, img=96, rails=False):
        P = np.load(os.path.join(FS.ROOT, "data/flick_pose.npz"))
        self.low_rel = P["low_rel"]
        self.home = np.array([0.0, 0.0, 0.0036 - self.low_rel[2] - 0.007])   # fingertip sweep bottoms out near striker mid-height (calibrated with a scripted full flick)
        self.m = FS.build(home=tuple(self.home), rails=rails).compile(); self.d = mujoco.MjData(self.m); m = self.m
        self.d_scratch = mujoco.MjData(m)
        self.rng = np.random.default_rng(seed); self.tasks = list(tasks)
        self.hu = np.arange(20); self.hq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(20)])
        self.hv = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(20)])
        wn = ["wx", "wy", "wz", "wr1", "wr2", "wr3"]
        self.wq = np.array([m.joint(n).qposadr[0] for n in wn]); self.wv = np.array([m.joint(n).dofadr[0] for n in wn])
        self.wu = np.array([m.actuator("a_" + n).id for n in wn])
        self.q0, self.c0 = P["q_hand"], P["ctrl_hand"]
        self.lo, self.hi = m.actuator_ctrlrange[:20, 0], m.actuator_ctrlrange[:20, 1]
        self.obj = {k: (m.body(k).id, m.joint(k + "_free").qposadr[0], m.joint(k + "_free").dofadr[0], m.geom(k + "_geom").id)
                    for k in ["striker", "football"] + [f"coin{i}" for i in range(FS.N_COINS)]}
        self.hand_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("r_") and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.tips = [m.body(f"r_{f}_distal").id for f in ["index_finger", "middle_finger", "thumb"]]
        self.surface = m.geom("surface").id
        self.n_sub = int(round(DT_CTRL / m.opt.timestep)); self.act_dim = 26
        self.renderer = mujoco.Renderer(m, img, img) if render else None
        self.cam_ids = [m.camera(c).id for c in FS.CAM_NAMES]
        self.prec = 1.0                  # precision curriculum (float, or a dict per task): tolerances shrink as the trainer sees hits
        self.task_p = None               # task sampling weights
        self.task = "carrom"; self.obs_dim = len(self.reset())

    # ---------- helpers
    def park(self, k, i=0):
        _, qa, da, _ = self.obj[k]; self.d.qpos[qa:qa + 7] = [3 + 0.2 * i, 3 + 0.3 * (k == "football"), 0.5, 1, 0, 0, 0]; self.d.qvel[da:da + 6] = 0

    def contacts(self):
        """(hand-object force, hand-surface force) for the active object."""
        d, m = self.d, self.m; og = self.obj[self.task_obj][3]; fo = fs = 0.0; f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            h1, h2 = g1 in self.hand_geoms, g2 in self.hand_geoms
            if not (h1 or h2): continue
            other = g2 if h1 else g1
            if other == og: mujoco.mj_contactForce(m, d, i, f6); fo += abs(f6[0])
            elif other == self.surface: mujoco.mj_contactForce(m, d, i, f6); fs += abs(f6[0])
        return fo, fs

    def sample_cmd(self):
        r = self.rng
        if self.task == "carrom":
            sp, yaw, el = r.uniform(0.5, self.vmax_cmd['carrom']), r.uniform(-0.3, 0.3), 0.0
        else:
            sp, yaw, el = r.uniform(0.8, self.vmax_cmd['football']), r.uniform(-0.2, 0.2), np.radians(r.uniform(15, 50))
        return sp * np.array([np.cos(el) * np.cos(yaw), np.cos(el) * np.sin(yaw), np.sin(el)])

    vmax_cmd = {'carrom': 2.0, 'football': 3.5}    # a plain scripted index flick gives ~2.3 m/s (striker) and 3-4.4 m/s (triangle)

    # ---------- episode
    def reset(self, task=None, cmd=None, layout=None):
        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        self.task = task or r.choice(self.tasks, p=self.task_p); self.task_obj = "striker" if self.task == "carrom" else "football"
        for i, k in enumerate(self.obj): self.park(k, i)
        jit = np.array([r.uniform(-0.01, 0.01), r.uniform(-0.01, 0.01), r.uniform(-0.003, 0.004), r.uniform(-0.1, 0.1), 0, 0])
        self.wrist_tgt = jit.copy(); d.qpos[self.wq] = jit; d.ctrl[self.wu] = jit
        d.qpos[self.hq] = self.q0; d.ctrl[self.hu] = self.c0
        b, qa, da, g = self.obj[self.task_obj]
        if self.task == "carrom":
            fr = r.uniform(0.08, 0.25); m.body_mass[b] = r.uniform(0.014, 0.016)
            pos = [self.low_rel[0] - 0.012 + FS.STRIKER_R + r.uniform(-0.008, 0.008), self.low_rel[1] + r.uniform(-0.008, 0.008), FS.STRIKER_HH]
            quat = [1, 0, 0, 0]
        else:
            fr = r.uniform(0.3, 0.6); m.body_mass[b] = r.uniform(0.001, 0.002)
            hgt = FS.TRI_S * np.sqrt(3) / 2
            pos = [self.low_rel[0] + 0.02 + FS.TRI_T / 2 + r.uniform(-0.008, 0.008), self.low_rel[1] + r.uniform(-0.008, 0.008), hgt / 3 + 1e-4]
            quat = [1, 0, 0, 0]
        m.geom_friction[self.surface, 0] = fr; m.geom_friction[g, 0] = fr
        mujoco.mj_setConst(m, self.d_scratch)
        if layout is not None: pos = layout
        d.qpos[qa:qa + 3] = pos; d.qpos[qa + 3:qa + 7] = quat
        mujoco.mj_forward(m, d)
        for _ in range(10): mujoco.mj_step(m, d)
        self.cmd = self.sample_cmd() if cmd is None else np.asarray(cmd, float)
        self.prev_a = np.zeros(self.act_dim); self.t = 0; self.touch_steps = 0; self.sep_steps = 0; self.v_sep = None; self.touched = False
        self.nbad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self.ep = dict(ret=0.0, touches=0, push_steps=0)
        return self.obs()

    def step(self, a):
        m, d = self.m, self.d; a = np.clip(a, -1, 1)
        self.wrist_tgt[:3] += 0.0005 * a[:3]; self.wrist_tgt[3:] += 0.004 * a[3:6]          # aim only: <=5 cm/s, <=0.4 rad/s
        self.wrist_tgt = np.clip(self.wrist_tgt, [-0.03, -0.03, -0.01, -0.4, -0.25, -0.25], [0.03, 0.03, 0.02, 0.4, 0.25, 0.25])
        d.ctrl[self.wu] = self.wrist_tgt
        up, dn = a[6:] > 0, a[6:] <= 0
        tgt = self.c0 + np.where(up, a[6:] * (self.hi - self.c0), a[6:] * (self.c0 - self.lo))
        d.ctrl[self.hu] = tgt
        self.fo_max = self.fs_max = 0.0
        for _ in range(self.n_sub):          # contacts checked every 2 ms substep: a 1.5 g triangle can be struck and gone within one 10 ms step
            mujoco.mj_step(m, d); fo, fs = self.contacts(); self.fo_max = max(self.fo_max, fo); self.fs_max = max(self.fs_max, fs)
        self.fo_end = fo
        self.t += 1
        nb = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        if nb > self.nbad or not np.isfinite(d.qpos).all():
            self.nbad = nb; return self.obs(safe=True), 0.0, True, self.info(unstable=1.0)
        r, done = self.reward(a); self.prev_a = a; self.ep["ret"] += r
        return self.obs(), r, done, (self.info() if done else {})

    def obj_vel(self):
        b = self.obj[self.task_obj][0]; v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0); return v[3:], v[:3]

    def reward(self, a):
        d = self.d; fs = self.fs_max; v, w = self.obj_vel(); r = 0.0; done = False
        b = self.obj[self.task_obj][0]; op = d.xpos[b]
        tip = d.xpos[self.tips[0]]; dist = np.linalg.norm(tip - op)
        if not self.touched: r += 0.02 * (1 - np.tanh(30 * dist))            # find the object (small)
        if self.fo_max > 0.01:
            self.touched = True; self.touch_steps += 1
            if self.touch_steps > 3: r -= 0.3; self.ep["push_steps"] += 1   # >30 ms in contact is a push, not a flick
            if self.fo_end > 0.01: self.sep_steps = 0; self.v_sep = None
            else: self.v_sep = v.copy(); self.ep["touches"] += 1; self.touch_steps = 0; self.sep_steps = 1   # struck and released within this step
        elif self.touched:
            if self.v_sep is None: self.v_sep = v.copy(); self.ep["touches"] += 1; self.touch_steps = 0
            self.sep_steps += 1
        r -= 0.05 * min(fs, 10.0)                                             # don't pound the board
        r -= 0.002 * float(np.sum((a - self.prev_a) ** 2))
        moving = np.linalg.norm(v) > 0.1
        if self.v_sep is not None and self.sep_steps >= 3:                     # clean separation: score the launch
            if moving or np.linalg.norm(self.v_sep) > 0.1:
                vs = self.v_sep if self.task == "football" else self.v_sep * [1, 1, 0]
                err = np.linalg.norm(vs - self.cmd); pr = self.prec[self.task] if isinstance(self.prec, dict) else self.prec
                sig = (0.1 + 0.1 * np.linalg.norm(self.cmd)) * pr
                cos = float(vs @ self.cmd / (np.linalg.norm(vs) * np.linalg.norm(self.cmd) + 1e-9))
                self.score = dict(err=err, cos=cos, speed=float(np.linalg.norm(vs)), cmd_speed=float(np.linalg.norm(self.cmd)),
                                  ang_err_deg=float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
                ang = self.score["ang_err_deg"]; self.score["sig"] = sig
                r += 10 * np.exp(-(err / sig) ** 2) + 4 * np.exp(-(ang / (8.0 * pr)) ** 2) + 2 * max(cos, 0) + 2 * min(np.linalg.norm(vs) / np.linalg.norm(self.cmd), 1.0)
                r -= 2.0 * (self.ep["touches"] > 1)                            # double hit
                if self.task == "carrom": r -= 2.0 * min(abs(self.v_sep[2]), 1.0)   # striker must slide, not hop off the board
                done = True
        if not done and self.t >= EP_LEN:
            r -= 1.0; done = True; self.score = None
        return r, done

    def info(self, unstable=0.0):
        s = getattr(self, "score", None) if not unstable else None
        return dict(ret=self.ep["ret"], task=self.task, launched=float(s is not None), err=s["err"] if s else np.nan,
                    ang_err_deg=s["ang_err_deg"] if s else np.nan, speed=s["speed"] if s else 0.0, cmd_speed=float(np.linalg.norm(self.cmd)),
                    rel_speed_err=(abs(s["speed"] - s["cmd_speed"]) / s["cmd_speed"]) if s else np.nan,
                    hit=float(s is not None and s["err"] < s["sig"]), ang_lt2=float(s is not None and s["ang_err_deg"] < 2.0),
                    spd_lt10=float(s is not None and abs(s["speed"] - s["cmd_speed"]) < 0.1 * s["cmd_speed"]), prec=(self.prec[self.task] if isinstance(self.prec, dict) else self.prec),
                    push_steps=self.ep["push_steps"], touches=self.ep["touches"], len=self.t, unstable=unstable, timeout=0.0)

    def proprio(self):
        d = self.d
        return np.concatenate([d.qpos[self.wq], 0.1 * d.qvel[self.wv], d.qpos[self.hq], 0.05 * d.qvel[self.hv], self.wrist_tgt, self.prev_a])

    def obs(self, safe=False):
        d = self.d; b = self.obj[self.task_obj][0]; v, w = self.obj_vel()
        o = np.concatenate([self.proprio(), d.xpos[b] - d.xpos[self.tips[0]], d.xpos[b] - d.xpos[self.tips[1]], d.xpos[b] - self.home, d.xquat[b],
                            v, 0.1 * w, self.cmd, [self.task == "carrom", self.task == "football"],
                            [float(self.touched), min(self.touch_steps, 5) / 5, self.t / EP_LEN]])
        return np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0) if safe else o

    def render_cams(self):
        out = []
        for c in self.cam_ids: self.renderer.update_scene(self.d, camera=c); out.append(self.renderer.render())
        return np.stack(out)
