"""Typing scene: two Wuji hands, palm down on 6-DoF wrists, over a sprung QWERTY keyboard (26 letters + space bar).

World frame: +x to the typist's right, +y away from the typist, +z up.  Keyboard origin is the centre of the home row's
left edge at table height.  Keys are boxes on slide joints with a spring back to the top; a key counts as pressed when it
is pushed down past PRESS_AT, and released again once it comes back above RELEASE_AT.
"""
import os, numpy as np, mujoco
from scene import look_xyaxes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_DIR = os.path.join(ROOT, "third_party_dl/wuji-description/hand2/hand2_1/body")

# Standard ANSI keyboard (user requirement: an average-sized human keyboard): 19.05 mm key pitch (1 u), 18 mm caps,
# 4 mm travel, actuation at 2 mm and about 0.55 N (55 gf).  The Wuji fingertips are about 24 mm apart, wider than the keys.
PITCH = 0.01905
CAP = 0.018                 # key cap width (square)
CAP_H = 0.004               # half-height of a cap
TRAVEL = 0.004              # key travel
PRESS_AT, RELEASE_AT = 0.002, 0.0012
KEY_K = 275.0               # spring, N/m: 0.55 N at the 2 mm actuation point
KB_Z = 0.03                 # keyboard top surface height (caps at rest sit on it)
ROWS = [("qwertyuiop", 0.0, 1), ("asdfghjkl", 0.25, 0), ("zxcvbnm", 0.75, -1)]   # (keys, x stagger in pitches, row y index)
SPACE_W = 6.25 * PITCH - (PITCH - CAP)          # 6.25 u space bar
SPACE_X = 5.25 * PITCH                          # centred under the gap between G and H
SPACE_Y = -2 * PITCH

# hand frame -> world.  In the Wuji model the fingers point along -z_h and the thumb sits at +x_h; the palm normal is +y_h for
# both hands (the left model is mirrored, so its z_h maps the other way).  Both hands: palm down, fingers toward +y, thumbs toward the middle.
R_RIGHT = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], dtype=float)    # columns: x_h -> -x, y_h -> -z, z_h -> -y
R_LEFT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)       # columns: x_h -> +x, y_h -> +z, z_h -> -y (mirrored model)


def key_layout():
    """{char: (x, y)} of each cap centre in world coordinates."""
    out = {}
    for keys, stag, row in ROWS:
        for i, c in enumerate(keys): out[c] = ((i + stag + 0.5) * PITCH, row * PITCH)
    out[" "] = (SPACE_X, SPACE_Y)
    return out


KEYS = key_layout()
KEY_ORDER = list("abcdefghijklmnopqrstuvwxyz") + [" "]

# ---- full ANSI layout (typing t5): number row, punctuation and both Shift keys. Same pitch and stagger as the letters:
# '1' sits half a pitch left of 'q' (tab 1.5 u, '1' starts at 1 u); left Shift 2.25 u ends where 'z' starts, right Shift 2.75 u
# starts after '/'. Capitals and shifted symbols are chords: Shift (opposite hand's pinky) held while the base key goes down.
FULL_ROWS = [("`1234567890-=", -1.5, 2), ("qwertyuiop[]", 0.0, 1), ("asdfghjkl;'", 0.25, 0), ("zxcvbnm,./", 0.75, -1)]
KEY_NAMES = {" ": "space", ",": "comma", ".": "period", "/": "slash", ";": "semicolon", "'": "quote", "[": "lbracket", "]": "rbracket",
             "-": "minus", "=": "equal", "`": "grave", "LS": "lshift", "RS": "rshift"}
WIDE = {" ": SPACE_W, "LS": 2.25 * PITCH - (PITCH - CAP), "RS": 2.75 * PITCH - (PITCH - CAP)}


def kname(c): return KEY_NAMES.get(c, c)


def full_layout():
    out = {}
    for keys, stag, row in FULL_ROWS:
        for i, c in enumerate(keys): out[c] = ((i + stag + 0.5) * PITCH, row * PITCH)
    out[" "] = (SPACE_X, SPACE_Y); out["LS"] = (-0.375 * PITCH, -PITCH); out["RS"] = (12.125 * PITCH, -PITCH)
    return out


KEYS_FULL = full_layout()
KEY_ORDER_FULL = [c for r in FULL_ROWS for c in r[0]] + [" ", "LS", "RS"]
SHIFT = {**{c.upper(): c for c in "abcdefghijklmnopqrstuvwxyz"}, **dict(zip("~!@#$%^&*()_+{}:\"<>?", "`1234567890-=[];',./"))}
UNSHIFT = {v: k for k, v in SHIFT.items()}
# touch-typing hand assignment, used only to tell the policy which hand should reach for a key (shaping), not which finger
LEFT_KEYS = set("qwertasdfgzxcvb")
FINGER_TIPS = ["thumb_tip", "index_finger_tip", "middle_finger_tip", "ring_finger_tip", "pinky_tip"]
# wrist home: in the ready pose the index fingertip is 32 mm inboard, 166 mm forward and 70 mm below the wrist base, so this puts
# the index fingers over F and J with the tips about 15 mm above the caps
HOME = {"l": np.array([KEYS["f"][0] - 0.032, -0.168, KB_Z + 0.085]), "r": np.array([KEYS["j"][0] + 0.032, -0.168, KB_Z + 0.085])}
READY = {"J0": 0.55, "J2": 0.45, "J3": 0.35}      # finger MCP flex / PIP / DIP targets of the ready (claw) pose
# thumb THJ0..3 of the ready pose, from a grid search that puts each thumb tip about 6 mm above its half of the space bar
READY_THUMB = {"l": [1.2, -0.2, 0.0, 0.0], "r": [1.2, -0.2, 0.0, 0.0]}


def hand_hulls(side, k=96):
    """Collision meshes reduced to k farthest-point vertices, cached per side (MuJoCo collides their convex hulls)."""
    cache = os.path.join(ROOT, f"data/hand_hulls_{side}_{k}.npz")
    if os.path.exists(cache): return dict(np.load(cache))
    hs = mujoco.MjSpec.from_file(os.path.join(HAND_DIR, f"mjcf/{side}.xml")); hs.meshdir = os.path.join(HAND_DIR, f"meshes/{side}/")
    hm = hs.compile(); out = {}
    for g in range(hm.ngeom):
        if hm.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (hm.geom_contype[g] or hm.geom_conaffinity[g]): continue
        mid = hm.geom_dataid[g]; v = hm.mesh_vert[hm.mesh_vertadr[mid]:hm.mesh_vertadr[mid] + hm.mesh_vertnum[mid]]
        sel = [int(np.argmax(np.linalg.norm(v - v.mean(0), axis=1)))]; dmin = np.linalg.norm(v - v[sel[0]], axis=1)
        for _ in range(min(k, len(v)) - 1):
            sel.append(int(np.argmax(dmin))); dmin = np.minimum(dmin, np.linalg.norm(v - v[sel[-1]], axis=1))
        key = hm.body(hm.geom_bodyid[g]).name
        out[key + "|v"] = v[sel]; out[key + "|pos"] = hm.geom_pos[g].copy(); out[key + "|quat"] = hm.geom_quat[g].copy()
    np.savez(cache, **out); return out


def add_hand(spec, parent, side):
    s = "left" if side == "l" else "right"
    hand = mujoco.MjSpec.from_file(os.path.join(HAND_DIR, f"mjcf/{s}.xml")); hand.meshdir = os.path.join(HAND_DIR, f"meshes/{s}/")
    for b in hand.bodies: b.gravcomp = 1.0
    for mt in hand.materials: mt.name = f"{side}_{mt.name}"                 # both hands ship the same material names
    for g in hand.geoms:
        if g.material: g.material = f"{side}_{g.material}"
    hulls = hand_hulls(s)
    for g in hand.geoms:
        if (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH:
            bn = g.parent.name
            hand.add_mesh(name=bn + "_hull", uservert=hulls[bn + "|v"].flatten().tolist())
            g.meshname = bn + "_hull"; g.pos = hulls[bn + "|pos"]; g.quat = hulls[bn + "|quat"]
        if g.contype or g.conaffinity:
            g.friction = [0.8, 0.01, 0.0005]; g.condim = 3; g.solref = [0.004, 1]; g.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    q = np.zeros(4); mujoco.mju_mat2Quat(q, (R_LEFT if side == "l" else R_RIGHT).flatten())
    parent.add_frame(name=f"{side}_hand_frame", quat=q.tolist()).attach_body(hand.body(f"{side}_mount"), "", "")


def add_wrist(spec, side, home=None, ranges=(0.14, 0.08, 0.06)):
    """6-DoF wrist (x/y/z slides, then three hinges) carrying a hand; home and slide ranges default to the typing scene's"""
    base = spec.worldbody.add_body(name=f"{side}_wrist_base", pos=(HOME[side] if home is None else np.asarray(home)).tolist())
    for nm, ax, rg in zip("xyz", ([1, 0, 0], [0, 1, 0], [0, 0, 1]), ranges):
        base.add_joint(name=f"{side}_w{nm}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=[-rg, rg], damping=20, armature=0.5)
    r1 = base.add_body(name=f"{side}_wrist_r1"); r1.add_joint(name=f"{side}_wr1", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[-0.5, 0.5], damping=2, armature=0.02)
    r2 = r1.add_body(name=f"{side}_wrist_r2"); r2.add_joint(name=f"{side}_wr2", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], range=[-0.5, 0.5], damping=2, armature=0.02)
    r3 = r2.add_body(name=f"{side}_wrist_r3"); r3.add_joint(name=f"{side}_wr3", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-0.5, 0.5], damping=2, armature=0.02)
    for b in (base, r1, r2, r3): b.mass = 0.05; b.inertia = [1e-4] * 3; b.explicitinertial = True; b.gravcomp = 1.0
    add_hand(spec, r3, side)
    for nm, kp, fr in [("wx", 400, 40), ("wy", 400, 40), ("wz", 400, 40), ("wr1", 30, 5), ("wr2", 30, 5), ("wr3", 30, 5)]:
        j = f"{side}_{nm}"; a = spec.add_actuator(name="a_" + j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        kv = 2 * np.sqrt(kp * (0.8 if nm[1] in "xyz" else 0.05))
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp; a.biasprm[1] = -kp; a.biasprm[2] = -kv; a.forcerange = [-fr, fr]; a.forcelimited = True


def add_keyboard(spec, letters=False, full=False):
    wb = spec.worldbody; KO, KP = (KEY_ORDER_FULL, KEYS_FULL) if full else (KEY_ORDER, KEYS)
    if letters:        # printed legends (render only): data/key_textures/<key>.png, made by make_key_textures()
        make_key_textures(KO)
        for c in KO:
            for n in (kname(c), kname(c) + "_dn"):
                spec.add_texture(name=f"tex_{n}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=os.path.join(ROOT, f"data/key_textures/{n}.png"))
                mt = spec.add_material(name=f"mat_{n}"); mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"tex_{n}"; mt.rgba = [1, 1, 1, 1]
    x0, x1 = (-1.6 * PITCH, 13.6 * PITCH) if full else (-0.6 * PITCH, 10.6 * PITCH)
    y0, y1 = SPACE_Y - 0.7 * PITCH, (2.7 if full else 1.7) * PITCH
    wb.add_geom(name="kb_base", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.006],
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, KB_Z - TRAVEL - 0.008], rgba=[0.16, 0.16, 0.18, 1])
    for c in KO:
        x, y = KP[c]; w = WIDE.get(c, CAP)
        kb = wb.add_body(name=f"key_{kname(c)}", pos=[x, y, KB_Z - CAP_H])
        kb.add_joint(name=f"kj_{kname(c)}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-TRAVEL, 0],
                     stiffness=KEY_K, springref=0.0, damping=0.4, armature=0.001)
        g = kb.add_geom(name=f"kg_{kname(c)}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, CAP / 2, CAP_H], mass=0.004,
                        rgba=[0.93, 0.92, 0.88, 1], friction=[0.6, 0.005, 0.0001], condim=3, solref=[0.004, 1])
        if letters: g.material = f"mat_{kname(c)}"
        # the keys sit on rails, not on the base: no key-base or key-key contacts
        kb.add_site(name=f"ks_{kname(c)}", pos=[0, 0, CAP_H], size=[0.002, 0, 0], rgba=[0, 0, 0, 0])


def make_key_textures(order=KEY_ORDER):
    import cv2
    d = os.path.join(ROOT, "data/key_textures"); os.makedirs(d, exist_ok=True)
    for c in order:
      for dn in (False, True):                        # normal cap, and an orange "pressed" cap for renders
        n = kname(c) + ("_dn" if dn else ""); p = os.path.join(d, f"{n}.png")
        if os.path.exists(p): continue
        W = 512 if c == " " else 288 if c in ("LS", "RS") else 128; im = np.full((128, W, 3), 236, np.uint8)
        if dn: im[:] = (40, 140, 255)                 # BGR orange
        if c in ("LS", "RS"): t = "SHIFT"
        elif c.isalpha(): t = c.upper()
        elif c != " ": t = c                          # digits / punctuation: the shifted symbol above the base one
        else: t = ""
        if c in UNSHIFT and not c.isalpha():
            cv2.putText(im, UNSHIFT[c], (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 34), 3, cv2.LINE_AA)
            cv2.putText(im, t, (40, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 34), 3, cv2.LINE_AA)
        elif t:
            sc = 1.6 if len(t) > 1 else 2.6; (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, 6)
            cv2.putText(im, t, ((W - w) // 2, (128 + h) // 2), cv2.FONT_HERSHEY_SIMPLEX, sc, (30, 30, 34), 6, cv2.LINE_AA)
        cv2.imwrite(p, im)


def build(timestep=0.002, cams=True, full=False):
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.visual.global_.offwidth = 960; spec.visual.global_.offheight = 540
    wb = spec.worldbody
    wb.add_light(pos=[0.12, -0.3, 0.8], dir=[0, 0.3, -1], diffuse=[0.75, 0.75, 0.75], castshadow=False)
    wb.add_light(pos=[0.12, 0.4, 0.6], dir=[0, -0.4, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    wb.add_geom(name="desk", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01], pos=[0.12, 0, KB_Z - TRAVEL - 0.014], rgba=[0.5, 0.4, 0.32, 1],
                contype=0, conaffinity=0)
    add_keyboard(spec, letters=cams, full=full)
    for side in ("l", "r"): add_wrist(spec, side)
    # keys: contype 2 / conaffinity 1 -> they touch the hands (which use contype=conaffinity=1) but not each other or the base
    for g in spec.geoms:
        if g.name.startswith("kg_"): g.contype = 2; g.conaffinity = 1
        elif g.name == "kb_base": g.contype = 4; g.conaffinity = 1
    if cams:
        c = np.array([0.12, 0.0, KB_Z])
        for nm, p, tgt, fov in [("cam_front", c + [0.0, 0.40, 0.30], c + [0, -0.03, 0], 45), ("cam_top", c + [0, 0.0, 0.55], c + [0, 0.0, 0], 50),
                                ("cam_side", c + [0.42, -0.06, 0.12], c + [0, 0.0, 0.02], 45)]:
            wb.add_camera(name=nm, pos=p.tolist(), xyaxes=look_xyaxes(p, tgt, (0, 1, 0) if nm == "cam_top" else (0, 0, 1)), fovy=fov)
    return spec
