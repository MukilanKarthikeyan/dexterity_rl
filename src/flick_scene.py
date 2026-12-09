"""Flick scene: Wuji hand palm-down on a 6-DoF wrist over a flat surface, a carrom striker + coins, and a folded paper-football
triangle (thin prism with fluid drag).  Fingers point +x, palm faces -z, thumb toward +y."""
import os, numpy as np, mujoco
from scene import HAND_XML, decimated_hand_hulls, look_xyaxes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# real-world sizes (carrom: standard tournament pieces, approximately)
STRIKER_R, STRIKER_HH, STRIKER_M = 0.0206, 0.0036, 0.015
COIN_R, COIN_HH, COIN_M = 0.0151, 0.0045, 0.0055
BOARD = 0.74                       # carrom playing surface, square
POCKET_R = 0.0222
TRI_S, TRI_T, TRI_M = 0.035, 0.004, 0.0015   # paper football: equilateral side, folded thickness, mass
N_COINS = 3
CAM_NAMES = ["cam_wrist", "cam_front", "cam_side", "cam_top"]
# hand frame axes in world: x_h -> +y, y_h (palm normal) -> -z, z_h (fingers point -z_h) -> -x
R_HAND = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=float)


def tri_verts():
    h = TRI_S * np.sqrt(3) / 2
    tri = np.array([[-TRI_S / 2, -h / 3], [TRI_S / 2, -h / 3], [0, 2 * h / 3]])     # (y, z) about the centroid
    return np.array([[sx * TRI_T / 2, y, z] for sx in (-1, 1) for y, z in tri])


def add_hand(spec, parent):
    hand = mujoco.MjSpec.from_file(HAND_XML)
    hand.meshdir = os.path.join(os.path.dirname(HAND_XML), "../meshes/right/")
    for b in hand.bodies: b.gravcomp = 1.0
    hulls = decimated_hand_hulls()
    for g in hand.geoms:
        if (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH:
            bn = g.parent.name
            hand.add_mesh(name=bn + "_hull", uservert=hulls[bn + "|v"].flatten().tolist())
            g.meshname = bn + "_hull"; g.pos = hulls[bn + "|pos"]; g.quat = hulls[bn + "|quat"]
        if g.contype or g.conaffinity:
            g.friction = [1.0, 0.01, 0.0005]; g.condim = 4; g.solref = [0.003, 1]; g.solimp = [0.95, 0.99, 0.0005, 0.5, 2]
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R_HAND.flatten())
    mount = parent.add_frame(name="hand_frame", quat=q.tolist())
    mount.attach_body(hand.body("r_mount"), "", "")


def build(home=(0.0, 0.0, 0.1), rails=False, timestep=0.002, hand=True):
    spec = mujoco.MjSpec(); spec.compiler.degree = False
    o = spec.option; o.timestep = timestep; o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; o.impratio = 10
    o.density = 1.2; o.viscosity = 1.8e-5          # air, for the paper football's drag and lift
    spec.visual.global_.offwidth = 640; spec.visual.global_.offheight = 480
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.3, 0.9], dir=[-0.3, 0.3, -1], diffuse=[0.7, 0.7, 0.7], castshadow=False)
    wb.add_light(pos=[-0.4, 0.3, 0.9], dir=[0.4, -0.3, -1], diffuse=[0.4, 0.4, 0.4], castshadow=False)
    wb.add_geom(name="surface", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.0, 0.02], pos=[0.3, 0, -0.02],
                rgba=[0.86, 0.72, 0.5, 1], friction=[0.15, 0.005, 0.0001], condim=3)
    if rails:   # carrom frame around a 0.74 m board whose near baseline sits in front of the hand
        c = np.array([home[0] + BOARD / 2 - 0.10, home[1], 0])
        for i, (dx, dy, sx, sy) in enumerate([(BOARD / 2 + 0.03, 0, 0.03, BOARD / 2 + 0.06), (-BOARD / 2 - 0.03, 0, 0.03, BOARD / 2 + 0.06),
                                              (0, BOARD / 2 + 0.03, BOARD / 2, 0.03), (0, -BOARD / 2 - 0.03, BOARD / 2, 0.03)]):
            wb.add_geom(name=f"rail{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.012], pos=(c + [dx, dy, 0.012]).tolist(),
                        rgba=[0.35, 0.2, 0.1, 1], friction=[0.3, 0.005, 0.0001], solref=[0.004, 0.3])
    spec.add_mesh(name="tri_mesh", uservert=tri_verts().flatten().tolist())

    if hand: _add_wrist_hand(spec, wb, home)
    _add_objects(spec, wb, home, hand)
    return spec


def _add_wrist_hand(spec, wb, home):
    base = wb.add_body(name="wrist_base", pos=list(home))
    for nm, ax in [("wx", [1, 0, 0]), ("wy", [0, 1, 0]), ("wz", [0, 0, 1])]:
        base.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=[-0.2, 0.2], damping=20, armature=0.5)
    r1 = base.add_body(name="wrist_r1"); r1.add_joint(name="wr1", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=2, armature=0.02)   # yaw (aim)
    r2 = r1.add_body(name="wrist_r2"); r2.add_joint(name="wr2", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=2, armature=0.02)    # pitch
    r3 = r2.add_body(name="wrist_r3"); r3.add_joint(name="wr3", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=2, armature=0.02)    # roll
    for b in (base, r1, r2, r3): b.mass = 0.05; b.inertia = [1e-4] * 3; b.explicitinertial = True
    add_hand(spec, r3)
    r3.add_camera(name="cam_wrist", pos=[-0.06, 0.0, 0.07], xyaxes=look_xyaxes(np.array([-0.06, 0, 0.07]), np.array([0.12, 0, -0.09]), (0, 0, 1)), fovy=75)
    for nm, j, kp, fr in [("a_wx", "wx", 400, 40), ("a_wy", "wy", 400, 40), ("a_wz", "wz", 400, 40),
                          ("a_wr1", "wr1", 30, 5), ("a_wr2", "wr2", 30, 5), ("a_wr3", "wr3", 30, 5)]:
        a = spec.add_actuator(name=nm, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        kv = 2 * np.sqrt(kp * (0.8 if j[1] in "xyz" else 0.05))
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp; a.biasprm[1] = -kp; a.biasprm[2] = -kv; a.forcerange = [-fr, fr]; a.forcelimited = True


def _add_objects(spec, wb, home, hand):
    def disc(name, r, hh, mass, rgba, pos):
        b = wb.add_body(name=name, pos=pos); b.add_freejoint(name=name + "_free")
        b.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hh, 0], mass=mass, rgba=rgba,
                   friction=[0.15, 0.005, 0.0001], condim=4, solref=[0.003, 0.4], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
    disc("striker", STRIKER_R, STRIKER_HH, STRIKER_M, [0.92, 0.9, 0.82, 1], [3, 3, 0.1])
    for i in range(N_COINS):
        disc(f"coin{i}", COIN_R, COIN_HH, COIN_M, [0.15, 0.1, 0.08, 1] if i % 2 else [0.95, 0.85, 0.6, 1], [3 + 0.1 * (i + 1), 3, 0.1])
    fb = wb.add_body(name="football", pos=[3, 3.5, 0.1]); fb.add_freejoint(name="football_free")
    g = fb.add_geom(name="football_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tri_mesh", mass=TRI_M, rgba=[0.95, 0.95, 0.92, 1],
                    friction=[0.5, 0.005, 0.0001], condim=4, solref=[0.003, 0.4], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
    g.fluid_ellipsoid = 1.0      # ellipsoid fluid model: drag + lift on the thin triangle
    for nm, sz in [("goal_l", [0.004, 0.09]), ("goal_r", [0.004, 0.09]), ("goal_bar", [0.004, 0.06])]:   # visual-only uprights + crossbar, placed by the eval
        wb.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=sz + [0], pos=[3, -3, 0.5], rgba=[0.85, 0.15, 0.1, 1], contype=0, conaffinity=0)
    if not hand: return
    hx = np.array(home)
    for nm, p, tgt, up in [("cam_front", hx + [0.30, 0.0, 0.10], hx + [0.08, 0, -0.07], (0, 0, 1)),
                           ("cam_side", hx + [0.10, -0.25, 0.05], hx + [0.10, 0, -0.07], (0, 0, 1)),
                           ("cam_top", hx + [0.12, 0.0, 0.35], hx + [0.12, 0, -0.08], (1, 0, 0))]:
        wb.add_camera(name=nm, pos=p.tolist(), xyaxes=look_xyaxes(p, tgt, up), fovy=55)
