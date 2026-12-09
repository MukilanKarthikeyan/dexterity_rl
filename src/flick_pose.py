"""Starting pose for the flick: index curled, other fingers tucked, thumb swung clear.  (A thumb-catch 'loaded' pose was tried
first: no thumb target could hold the index against an extension command with this hand's actuators, so the policy starts
from a free curled index.)  Traces the fingertip sweep of a scripted full-extension flick to place objects.
Saves data/flick_pose.npz with hand qpos/ctrl and sweep geometry relative to the wrist base."""
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(__file__))
import flick_scene as FS

m = FS.build(home=(0, 0, 0.2)).compile(); d = mujoco.MjData(m)
A = {m.actuator(i).name: i for i in range(m.nu)}
lo, hi = m.actuator_ctrlrange[:20, 0], m.actuator_ctrlrange[:20, 1]
ctrl = np.zeros(20)
for f in ["MF", "RF", "LF"]: ctrl[A[f"r_{f}J0"]], ctrl[A[f"r_{f}J2"]], ctrl[A[f"r_{f}J3"]] = 1.3, 1.5, 1.0
ctrl[A["r_FFJ0"]], ctrl[A["r_FFJ2"]], ctrl[A["r_FFJ3"]] = 1.2, 1.6, 1.1
ctrl[A["r_THJ0"]], ctrl[A["r_THJ1"]], ctrl[A["r_THJ2"]], ctrl[A["r_THJ3"]] = -0.6, lo[A["r_THJ1"]], 0.2, 0.2
d.ctrl[:20] = ctrl
for _ in range(400): mujoco.mj_step(m, d)
hq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(20)])
q_hand = d.qpos[hq].copy()
tipb = m.body("r_index_finger_distal").id
H = FS.decimated_hand_hulls()
V = H["r_index_finger_distal|v"]   # hull verts in the body frame of the distal (as attached)
gid = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tipb and m.geom_contype[g]][0]
ext = ctrl.copy(); ext[A["r_FFJ0"]], ext[A["r_FFJ2"]], ext[A["r_FFJ3"]] = -0.3, 0.0, 0.0
d.ctrl[:20] = ext; path = []; vmax = 0; v = np.zeros(6)
for k in range(80):
    mujoco.mj_step(m, d)
    R = d.geom_xmat[gid].reshape(3, 3); P = d.geom_xpos[gid] + V @ R.T      # hull points in world
    low = P[P[:, 2].argmin()]; path.append((d.time, *low))
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tipb, v, 0); vmax = max(vmax, np.linalg.norm(v[3:]))
path = np.array(path); i = path[:, 3].argmin()
rel = path[i, 1:] - np.array([0, 0, 0.2])
print(f"free flick tip speed {vmax:.2f} m/s; lowest sweep point rel. wrist base {np.round(rel, 4)} at t={path[i, 0]:.3f}s")
print("sweep x range", path[:, 1].min().round(3), path[:, 1].max().round(3), " z range", path[:, 3].min().round(3), path[:, 3].max().round(3))
np.savez(os.path.join(FS.ROOT, "data/flick_pose.npz"), q_hand=q_hand, ctrl_hand=ctrl, ext_ctrl=ext, low_rel=rel, vmax=vmax, path=path)
