"""Key-vector retargeting of MediaPipe world landmarks onto the Wuji hand2 (right) MJCF.
Output: data/prior/grip_qpos.npz with per-frame joint vectors + Gaussian/PCA prior."""
import glob, os, sys, numpy as np, mujoco
HAND = sys.argv[1]; LM = sys.argv[2]; OUT = sys.argv[3]; CLIPS = sys.argv[4].split(",")
m = mujoco.MjModel.from_xml_path(HAND); d = mujoco.MjData(m)
B = lambda n: m.body(n).id; S = lambda n: m.site(n).id
fingers = {  # mediapipe idx -> robot (kind, id)
 "thumb":  ([1, 2, 3, 4],     [("b", B("r_thumb_proximal")), ("b", B("r_thumb_middle")), ("b", B("r_thumb_distal")), ("s", S("r_thumb_tip"))]),
 "index":  ([5, 6, 7, 8],     [("b", B("r_index_finger_proximal")), ("b", B("r_index_finger_middle")), ("b", B("r_index_finger_distal")), ("s", S("r_index_finger_tip"))]),
 "middle": ([9, 10, 11, 12],  [("b", B("r_middle_finger_proximal")), ("b", B("r_middle_finger_middle")), ("b", B("r_middle_finger_distal")), ("s", S("r_middle_finger_tip"))]),
 "ring":   ([13, 14, 15, 16], [("b", B("r_ring_finger_proximal")), ("b", B("r_ring_finger_middle")), ("b", B("r_ring_finger_distal")), ("s", S("r_ring_finger_tip"))]),
 "pinky":  ([17, 18, 19, 20], [("b", B("r_pinky_proximal")), ("b", B("r_pinky_middle")), ("b", B("r_pinky_distal")), ("s", S("r_pinky_tip"))]),
}
def pos(k, i): return d.xpos[i] if k == "b" else d.site_xpos[i]
def jac(k, i):
    jp = np.zeros((3, m.nv))
    (mujoco.mj_jacBody if k == "b" else mujoco.mj_jacSite)(m, d, jp, None, i); return jp
mujoco.mj_forward(m, d)
anchor_mp = [0, 5, 9, 13, 17]
anchor_rb = np.array([d.xpos[B("r_wrist")] + [0, 0, 0.0]] + [pos(*fingers[f][1][0]) for f in ["index", "middle", "ring", "pinky"]])
rob_len = {f: sum(np.linalg.norm(pos(*r[1][j + 1]) - pos(*r[1][j])) for j in range(3)) for f, r in fingers.items()}
def kabsch(P, Q):  # find s,R,t with s R P + t ~ Q, no reflection
    pc, qc = P.mean(0), Q.mean(0); P0, Q0 = P - pc, Q - qc
    U, Sv, Vt = np.linalg.svd(P0.T @ Q0); dd = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, dd]); R = Vt.T @ D @ U.T; s = (Sv * np.diag(D)).sum() / (P0 ** 2).sum()
    res = np.linalg.norm(s * P0 @ R.T - Q0, axis=1).mean(); return s, R, qc - s * R @ pc, res
lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
def solve(W, q0):
    s, R, t, res = kabsch(W[anchor_mp], anchor_rb)
    _, _, _, res_m = kabsch(W[anchor_mp] * [-1, 1, 1], anchor_rb)
    Wr = (s * W @ R.T) + t
    targets = []
    for f, (mi, rb) in fingers.items():
        hl = sum(np.linalg.norm(W[mi[j + 1]] - W[mi[j]]) for j in range(3)) if f != "thumb" else None
        base = pos(*rb[0]).copy()
        sc = rob_len[f] / (s * sum(np.linalg.norm(W[mi[j + 1]] - W[mi[j]]) for j in range(3)))
        for j in range(1, 4): targets.append((rb[j], base + sc * (Wr[mi[j]] - Wr[mi[0]]), 3.0 if j == 3 else 1.0))
    q = q0.copy()
    for it in range(60):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        Js, es = [], []
        for (k, i), tgt, w in targets: Js.append(w * jac(k, i)); es.append(w * (tgt - pos(k, i)))
        # thumb-index / thumb-middle tip vectors (chopstick pinch geometry)
        J = np.vstack(Js); e = np.concatenate(es)
        dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(m.nv), J.T @ e)
        q = np.clip(q + dq, lo, hi)
        if np.linalg.norm(dq) < 1e-5: break
    err = np.sqrt(np.mean(np.sum(e.reshape(-1, 3) ** 2, 1)))
    return q, res, res_m, err
allq, meta = [], []
for c in CLIPS:
    recs = np.load(os.path.join(LM, c + ".npy"), allow_pickle=True)
    q = np.zeros(m.nq); kept = 0
    for r in recs:
        if r["score"] < 0.6: continue
        if r["hand"] != "Left": continue
        qn, res, res_m, err = solve(r["world"] * [1, 1, -1], q)  # MediaPipe world frame is left-handed
        if r["hand"] != "Left": continue    # MediaPipe labels assume a mirrored image: "Left" = subject's right (chopstick) hand
        if err > 0.035: continue          # poor fit (weighted keypoint RMS)
        q = qn; allq.append(qn); meta.append((c, r["t"])); kept += 1
    print(c, "kept", kept, "/", len(recs))
Q = np.array(allq)
mu = Q.mean(0); C = np.cov(Q.T) + 1e-4 * np.eye(m.nq)
U, Sv, _ = np.linalg.svd(Q - mu, full_matrices=False); evals, evecs = Sv ** 2 / (len(Q) - 1), _
pcs = np.linalg.svd(Q - mu, full_matrices=False)[2]
var = evals / evals.sum()
print("frames", len(Q), "PCA variance explained (first 6):", np.round(np.cumsum(var)[:6], 3))
names = [m.joint(j).name for j in range(m.njnt)]
for j, n in enumerate(names): print(f"  {n:28s} mean {mu[j]:+.2f}  std {np.sqrt(C[j, j]):.2f}")
os.makedirs(OUT, exist_ok=True)
np.savez(os.path.join(OUT, "grip_prior.npz"), Q=Q, mu=mu, cov=C, pcs=pcs, pc_std=np.sqrt(evals), var=var, names=names,
         clip=np.array([a for a, _ in meta]), t=np.array([b for _, b in meta]))
