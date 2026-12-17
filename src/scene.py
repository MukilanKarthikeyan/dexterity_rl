"""Scene builder: Wuji hand2 (right) on a 6-DoF wrist, two tapered pointed chopsticks, table, one object, 4 cameras."""
import os, numpy as np, mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_XML = os.path.join(ROOT, "third_party_dl/wuji-description/hand2/hand2_1/body/mjcf/right.xml")

# chopstick geometry (metres): round taper ending in a point
CS_LEN, CS_R_BACK, CS_R_SHOULDER, CS_SHOULDER, CS_MASS = 0.230, 0.0035, 0.0014, 0.222, 0.010
TABLE_Z = 0.0
OBJ_TYPES = ["cylinder", "cube", "sphere", "pill"]   # "squares" -> cubes, "circles" -> spheres/beads, "pills" -> capsules
CAM_NAMES = ["cam_wrist", "cam_front", "cam_side", "cam_top"]


def look_xyaxes(pos, target, up=(0, 0, 1)):
    """MuJoCo camera xyaxes for a camera at pos looking at target (camera looks along -z)."""
    f = np.asarray(target, float) - pos; f /= np.linalg.norm(f)
    x = np.cross(f, up); x /= np.linalg.norm(x); y = np.cross(x, f)
    return np.r_[x, y].tolist()


WS = np.array([-0.04, 0.11, 0.02])     # workspace centre (below the chopstick tips at the wrist home pose)


def chopstick_verts(n=12):
    """Convex tapered rod along +z from z=0 (back) to z=CS_LEN (pointed tip)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)
    return np.vstack([ring(CS_R_BACK, 0.0), ring(CS_R_SHOULDER, CS_SHOULDER), [[0, 0, CS_LEN]]])


def add_chopstick(spec, name, rgba):
    body = spec.worldbody.add_body(name=name)
    body.add_freejoint(name=name + "_free")
    body.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="chopstick_mesh", rgba=rgba,
                  mass=CS_MASS, friction=[0.8, 0.01, 0.0005], condim=4, solref=[0.003, 1], solimp=[0.95, 0.99, 0.0005, 0.5, 2],
                  priority=1)
    body.add_site(name=name + "_tip", pos=[0, 0, CS_LEN], size=[0.001] * 3, rgba=[1, 0, 0, 1])
    body.add_site(name=name + "_mid", pos=[0, 0, 0.11], size=[0.001] * 3)
    return body


def decimated_hand_hulls(k=96):
    """Collision meshes of the hand reduced to k farthest-point-sampled vertices (their convex hull is what MuJoCo collides)."""
    cache = os.path.join(ROOT, f"data/hand_hulls_{k}.npz")
    if os.path.exists(cache): return dict(np.load(cache))
    hs = mujoco.MjSpec.from_file(HAND_XML); hs.meshdir = os.path.join(os.path.dirname(HAND_XML), "../meshes/right/")
    hm = hs.compile(); out = {}
    for g in range(hm.ngeom):
        if hm.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (hm.geom_contype[g] or hm.geom_conaffinity[g]): continue
        mid = hm.geom_dataid[g]; v = hm.mesh_vert[hm.mesh_vertadr[mid]:hm.mesh_vertadr[mid] + hm.mesh_vertnum[mid]]
        sel = [int(np.argmax(np.linalg.norm(v - v.mean(0), axis=1)))]; dmin = np.linalg.norm(v - v[sel[0]], axis=1)
        for _ in range(min(k, len(v)) - 1):
            sel.append(int(np.argmax(dmin))); dmin = np.minimum(dmin, np.linalg.norm(v - v[sel[-1]], axis=1))
        key = hm.body(hm.geom_bodyid[g]).name
        out[key + "|v"] = v[sel]; out[key + "|pos"] = hm.geom_pos[g].copy(); out[key + "|quat"] = hm.geom_quat[g].copy()
        out[key + "|orig"] = hm.geom_pos[g].copy()
    # NB: MuJoCo moves each mesh into its own inertial frame and folds that into the geom pose, so world placement is preserved.
    np.savez(cache, **out); return out


def build(timestep=0.002, img=64, pretty=False):
    """pretty=True adds presentation-only visuals (sky, floor, desk material, shadows); physics and geoms used by the task are unchanged."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 0
    spec.visual.global_.offwidth = 640; spec.visual.global_.offheight = 480
    spec.add_mesh(name="chopstick_mesh", uservert=chopstick_verts().flatten().tolist())
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.3, 0.8], dir=[-0.3, 0.3, -1], diffuse=[0.7, 0.7, 0.7], castshadow=False)
    wb.add_light(pos=[-0.4, 0.3, 0.8], dir=[0.4, -0.3, -1], diffuse=[0.4, 0.4, 0.4], castshadow=False)
    if pretty:
        T, B = mujoco.mjtTexture, mujoco.mjtBuiltin
        spec.add_texture(name="sky", type=T.mjTEXTURE_SKYBOX, builtin=B.mjBUILTIN_GRADIENT, rgb1=[0.86, 0.89, 0.93], rgb2=[0.42, 0.46, 0.52], width=512, height=3072)
        spec.add_texture(name="floor_tex", type=T.mjTEXTURE_2D, builtin=B.mjBUILTIN_CHECKER, rgb1=[0.62, 0.6, 0.57], rgb2=[0.58, 0.56, 0.53], width=512, height=512)
        mf = spec.add_material(name="floor_mat", texrepeat=[8, 8], reflectance=0.05); mf.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
        wb.add_geom(name="floor_vis", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, TABLE_Z - 0.75], material="floor_mat", contype=0, conaffinity=0, group=1)
        wb.add_light(name="key", pos=[0.6, 0.5, 1.4], dir=[-0.4, -0.35, -1], diffuse=[0.75, 0.73, 0.7], specular=[0.2, 0.2, 0.2], castshadow=True)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.02], pos=[0.15, 0, TABLE_Z - 0.02],
                rgba=[0.55, 0.42, 0.3, 1], friction=[0.6, 0.005, 0.0001], condim=4)

    # wrist base: 3 slides + 3 hinges (an abstracted arm), nominal orientation set at reset via joint qpos offsets
    base = wb.add_body(name="wrist_base", pos=[0, 0, 0])
    for nm, ax in [("wx", [1, 0, 0]), ("wy", [0, 1, 0]), ("wz", [0, 0, 1])]:
        base.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=[-0.6, 0.6], damping=20, armature=0.5)
    rx = base.add_body(name="wrist_r1"); rx.add_joint(name="wr1", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=2, armature=0.02)
    ry = rx.add_body(name="wrist_r2"); ry.add_joint(name="wr2", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=2, armature=0.02)
    rz = ry.add_body(name="wrist_r3"); rz.add_joint(name="wr3", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=2, armature=0.02)
    for b in (base, rx, ry, rz):
        b.mass = 0.05; b.inertia = [1e-4] * 3; b.explicitinertial = True
    mount = rz.add_frame(name="hand_frame")
    hand = mujoco.MjSpec.from_file(HAND_XML)
    hand.meshdir = os.path.join(os.path.dirname(HAND_XML), "../meshes/right/")
    for b in hand.bodies:
        b.gravcomp = 1.0                              # the arm/hand controller compensates the hand's own weight
    hulls = decimated_hand_hulls()
    for g in hand.geoms:
        if (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH:
            bn = g.parent.name
            hand.add_mesh(name=bn + "_hull", uservert=hulls[bn + "|v"].flatten().tolist())
            g.meshname = bn + "_hull"; g.pos = hulls[bn + "|pos"]; g.quat = hulls[bn + "|quat"]
        if g.contype or g.conaffinity:
            g.friction = [1.0, 0.01, 0.0005]; g.condim = 4
            g.solref = [0.003, 1]; g.solimp = [0.95, 0.99, 0.0005, 0.5, 2]
    mount.attach_body(hand.body("r_mount"), "", "")
    # wrist camera: rigidly mounted on the hand base, looking down the chopsticks
    wpos = np.array([-0.115, 0.055, -0.07]); wtgt = np.array([-0.05, 0.15, -0.19])   # hand frame: behind pinky side, looking down the sticks
    rz.add_camera(name="cam_wrist", pos=wpos.tolist(), xyaxes=look_xyaxes(wpos, wtgt, up=(0, 0, 1)), fovy=70)
    for nm, j, kp, fr in [("a_wx", "wx", 400, 40), ("a_wy", "wy", 400, 40), ("a_wz", "wz", 400, 40),
                          ("a_wr1", "wr1", 30, 5), ("a_wr2", "wr2", 30, 5), ("a_wr3", "wr3", 30, 5)]:
        a = spec.add_actuator(name=nm, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        kv = 2 * np.sqrt(kp * (0.8 if j.startswith("w") and j[1] in "xyz" else 0.05))   # ~critically damped
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp; a.biasprm[1] = -kp; a.biasprm[2] = -kv
        a.forcerange = [-fr, fr]; a.forcelimited = True; a.ctrllimited = False
    for nm, rgba in [("cs_upper", [0.85, 0.7, 0.45, 1]), ("cs_lower", [0.75, 0.6, 0.35, 1])]:
        add_chopstick(spec, nm, rgba)
    # object: one body per type, inactive ones parked far away (cheap randomization without recompiling)
    for t in OBJ_TYPES:
        ob = wb.add_body(name="obj_" + t, pos=[2 + OBJ_TYPES.index(t), 2, 0.05])
        ob.add_freejoint(name="obj_" + t + "_free")
        gt = {"cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "cube": mujoco.mjtGeom.mjGEOM_BOX,
              "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "pill": mujoco.mjtGeom.mjGEOM_CAPSULE}[t]
        ob.add_geom(name="obj_" + t + "_geom", type=gt, size=[0.01, 0.01, 0.01], rgba=[0.9, 0.2, 0.2, 1],
                    density=800, friction=[0.8, 0.01, 0.0005], condim=4, solref=[0.003, 1], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
    cams = {"cam_front": (WS + [0.0, 0.22, 0.10], (0, 0, 1)), "cam_side": (WS + [-0.22, 0.0, 0.10], (0, 0, 1)),
            "cam_top": (WS + [0.0, 0.02, 0.30], (0, 1, 0))}
    for nm, (p, up) in cams.items():
        wb.add_camera(name=nm, pos=p.tolist(), xyaxes=look_xyaxes(p, WS + [0, 0, 0.03], up), fovy=50)
    return spec


if __name__ == "__main__":
    import time
    m = build().compile(); d = mujoco.MjData(m)
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "ngeom", m.ngeom)
    mujoco.mj_forward(m, d)
    t = time.time(); n = 2000
    for _ in range(n): mujoco.mj_step(m, d)
    print(f"{n / (time.time() - t):.0f} steps/s (1 core)")
