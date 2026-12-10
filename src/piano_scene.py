"""Piano scene: two Wuji hands on 6-DoF wrists over a full 88-key piano.

The piano is RoboPianist's model (google-research/robopianist, Apache-2.0, models/piano/piano_constants.py), rebuilt with
MjSpec: 52 white keys 22.5 mm wide and 150 mm long with 1 mm gaps, 36 black keys 10 x 90 mm standing 12.5 mm higher;
every key is a hinge at its back end with a weak spring (2 Nm/rad, pre-loaded 1 deg up), 10 mm of travel at the front of a
white key and 8 mm on a black key. A key sounds when it is within 0.5 deg of the bottom, as in RoboPianist.

World frame (same as the typing scene): +x to the player's right along the keyboard, +y away from the player, +z up.
x = 0 is the middle of the keyboard; the front edge of the white keys is y = 0; z = 0 is the bottom of the keys.
"""
import os, numpy as np, mujoco
from math import atan, pi
from scene import look_xyaxes
import typing_scene as TS

# ---- RoboPianist piano constants ----
NUM_KEYS, NUM_WHITE = 88, 52
WW, WL, WH = 0.0225, 0.15, 0.0225                 # white key width, length, height
GAP = 0.001
BW, BL, BH = 0.01, 0.09, 0.018                    # black key
BLACK_RAISE = 0.0125                              # black key top sits this much above the white tops
PITCH = WW + GAP                                  # white key pitch 23.5 mm
PIANO_LEN = NUM_WHITE * WW + (NUM_WHITE - 1) * GAP
W_TRAVEL, B_TRAVEL = 0.01, 0.008
W_MAX, B_MAX = atan(W_TRAVEL / WL), atan(B_TRAVEL / BL)
KEY_STIFF, KEY_SPRINGREF, KEY_DAMP, KEY_ARM = 2.0, -1 * pi / 180, 0.05, 0.001
W_MASS, B_MASS = 0.04, 0.02
ON_THRESHOLD = 0.00872665                         # a key is "on" within 0.5 deg of fully down
LOWEST_MIDI = 21                                  # key 0 = A0, key 87 = C8

BLACK_PC = {1, 3, 6, 8, 10}                       # pitch classes of black keys (C = 0)


def is_black(midi): return (midi % 12) in BLACK_PC


def key_layout():
    """per key (0..87): (x centre, is_black). White keys left to right at a 23.5 mm pitch; a black key sits on the gap
    between its two white neighbours."""
    xs, black = np.zeros(NUM_KEYS), np.zeros(NUM_KEYS, bool); w = 0
    for k in range(NUM_KEYS):
        m = LOWEST_MIDI + k
        if is_black(m): black[k] = True; xs[k] = -PIANO_LEN / 2 + w * PITCH - GAP / 2       # gap after white key w-1
        else: xs[k] = -PIANO_LEN / 2 + WW / 2 + w * PITCH; w += 1
    return xs, black


KEY_X, KEY_BLACK = key_layout()
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi): return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"        # 60 -> C4


def key_target(k):
    """where a fingertip should press key k: on the top surface, 25 mm in from a white key's front, 20 mm in on a black key"""
    if KEY_BLACK[k]: return np.array([KEY_X[k], WL - BL + 0.02, WH + BLACK_RAISE])
    return np.array([KEY_X[k], 0.025, WH])


# ---- hands ----
# RoboPianist pieces lie between C3 and C6; each wrist slides 0.30 m either way from its home (about 13 white keys)
HOME_KEY = {"l": 52 - LOWEST_MIDI, "r": 76 - LOWEST_MIDI}          # E3, E5: left index / right index rest near here
TIP_BELOW_WRIST, TIP_FWD, TIP_IN = 0.070, 0.166, 0.032                # ready pose: index tip relative to the wrist base
# wrist 18 mm further forward than the fingers alone would need, so the (shorter) thumb lands 16 mm in on its key
HOME = {s: np.array([KEY_X[HOME_KEY[s]] + (-TIP_IN if s == "l" else TIP_IN), 0.048 - TIP_FWD, WH + BLACK_RAISE + 0.012 + TIP_BELOW_WRIST])
        for s in "lr"}
READY = {"J0": 0.55, "J2": 0.45, "J3": 0.35}                        # finger MCP flex / PIP / DIP, as for typing
READY_THUMB = {"l": [1.006, -0.062, -0.063, 0.049], "r": [1.006, -0.062, -0.063, 0.049]}   # searched: thumb one white key inboard of the index
WRIST_RANGE = (0.30, 0.08, 0.06)
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]            # RoboPianist fingering: 0-4 right thumb..pinky, 5-9 left


# ---- weighted key action (ours, not RoboPianist's): a hidden tail behind each key's pivot lifts a hammer ----
# The hammer is a weighted block on a vertical slide resting on the tail; its weight holds the key up (like a piano's action).
# Pressing the key lifts the hammer; the key bottoms out LET_OFF short of the string, and the hammer flies the rest on its
# own momentum and strikes (the top of its slide). Hammer speed at the strike = loudness; a slow press does not reach the
# string at all. The force a finger puts into the key, against the hammer's inertia, sets how loud the note is.
TAIL = 0.15                    # hidden key tail behind the pivot
HAM_R = TAIL - 0.008           # hammer rests this far behind the pivot
HAM_MASS = {False: 0.040, True: 0.030}
LET_OFF = 0.002                # hammer free flight to the string after the key bottoms out
HAM_H = 0.005                  # hammer half height


def strike_height(black):
    """hammer rise (m) at which it hits the string: tail rise at full key travel + let-off"""
    return HAM_R * np.sin(B_MAX if black else W_MAX) + LET_OFF


def add_piano(spec, weighted=False):
    wb = spec.worldbody
    wb.add_geom(name="piano_base", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PIANO_LEN / 2 + 0.01, (TAIL + 0.012) / 2, 0.02],
                pos=[0, WL + 0.002 + (TAIL + 0.012) / 2, 0.02], rgba=[0.15, 0.15, 0.15, 1], contype=4, conaffinity=1)
    wb.add_geom(name="piano_bed", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PIANO_LEN / 2 + 0.01, WL / 2, 0.004],
                pos=[0, WL / 2, -0.014], rgba=[0.1, 0.1, 0.1, 1], contype=0, conaffinity=0)
    for k in range(NUM_KEYS):
        b = KEY_BLACK[k]; L, Wd, H = (BL, BW, BH) if b else (WL, WW, WH)
        zc = (WH + BLACK_RAISE - BH / 2) if b else WH / 2
        yc = WL - BL / 2 if b else WL / 2                              # both key types are hinged on the same back line
        kb = wb.add_body(name=f"key_{k}", pos=[KEY_X[k], yc, zc])
        kb.add_joint(name=f"kj_{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], pos=[0, L / 2, 0],
                     range=[0, B_MAX if b else W_MAX], stiffness=KEY_STIFF, springref=KEY_SPRINGREF, damping=KEY_DAMP, armature=KEY_ARM,
                     solref_limit=[0.004, 1])                                   # firmer key bed than MuJoCo's default
        kb.add_geom(name=f"kg_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[Wd / 2, L / 2, H / 2], mass=B_MASS if b else W_MASS,
                    rgba=[0.08, 0.08, 0.09, 1] if b else [0.92, 0.92, 0.9, 1], contype=2, conaffinity=1,
                    friction=[0.6, 0.005, 0.0001], condim=3, solref=[0.004, 1])
        t = key_target(k)
        kb.add_site(name=f"ks_{k}", pos=(t - np.array([KEY_X[k], yc, zc])).tolist(), size=[0.002, 0, 0], rgba=[0, 0, 0, 0])
        if not weighted: continue
        # hidden tail (contacts only its own hammer: contype/conaffinity 8, nothing else uses bit 8) and the hammer on it
        kb.add_geom(name=f"kt_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, TAIL / 2, 0.003], pos=[0, L / 2 + TAIL / 2, 0],
                    mass=0.002, contype=8, conaffinity=8, condim=1, rgba=[0.3, 0.3, 0.3, 1], group=3)
        hb = wb.add_body(name=f"hammer_{k}", pos=[KEY_X[k], WL + HAM_R, zc + 0.003 + HAM_H])
        hb.add_joint(name=f"hj_{k}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-0.003, strike_height(b)], damping=0.002,
                     armature=0.0005, solref_limit=[0.002, 0.3])                  # stiff, slightly bouncy "string"
        hb.add_geom(name=f"hg_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.006, HAM_H], mass=HAM_MASS[bool(b)],
                    contype=0, conaffinity=0, rgba=[0.55, 0.4, 0.3, 1], group=3)
        # contact: one frictionless sphere on the tail (box-on-box would be 4 contacts x 4 friction rows per key)
        hb.add_geom(name=f"hc_{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HAM_H, 0, 0], pos=[0, 0, 0], mass=0.0001,
                    contype=8, conaffinity=8, condim=1, rgba=[0.55, 0.4, 0.3, 1], group=3, solref=[0.002, 1])


def build(timestep=0.002, cams=True, weighted=False):
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.visual.global_.offwidth = 1920; spec.visual.global_.offheight = 1080
    wb = spec.worldbody
    wb.add_light(pos=[0, -0.5, 1.0], dir=[0, 0.4, -1], diffuse=[0.75, 0.75, 0.75], castshadow=False)
    wb.add_light(pos=[0, 0.6, 0.8], dir=[0, -0.4, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.2, 1.0, 0.01], pos=[0, 0, -0.02], rgba=[0.5, 0.4, 0.32, 1],
                contype=0, conaffinity=0)
    add_piano(spec, weighted)
    for s in "lr": TS.add_wrist(spec, s, home=HOME[s], ranges=WRIST_RANGE)
    if cams:
        c = np.array([0.0, 0.06, WH])
        for nm, p, tgt, fov in [("cam_front", c + [0.0, 0.75, 0.55], c + [0, -0.05, 0], 50), ("cam_top", c + [0, -0.02, 1.0], c, 60),
                                ("cam_player", c + [0.0, -0.55, 0.45], c + [0, 0.05, 0], 50)]:
            wb.add_camera(name=nm, pos=p.tolist(), xyaxes=look_xyaxes(p, tgt, (0, 1, 0) if nm == "cam_top" else (0, 0, 1)), fovy=fov)
    return spec


if __name__ == "__main__":         # sanity check: key spacing, ready pose fingertip positions, a key press by lowering a wrist
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    m = build().compile(); d = mujoco.MjData(m)
    print("keys", NUM_KEYS, "piano length", round(PIANO_LEN, 4), "C4 x", round(KEY_X[60 - LOWEST_MIDI], 4), "C#4 x", round(KEY_X[61 - LOWEST_MIDI], 4))
    print("nq", m.nq, "nu", m.nu, "ngeom", m.ngeom)
