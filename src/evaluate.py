"""Evaluate a teacher (privileged) or student (cameras+proprio) checkpoint; write metrics json, force traces and webm videos."""
import os, sys, json, argparse, numpy as np, torch, cv2, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import env as E, scene
from ppo import ActorCritic
from distill import Student, IMG


def hero_cam(e):
    cam = mujoco.MjvCamera(); cam.lookat[:] = scene.WS + [0, 0, 0.05]; cam.distance = 0.42; cam.azimuth = 215; cam.elevation = -22
    return cam


def main(a):
    dev = torch.device("cuda"); ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    is_student = "prop_dim" in ck
    if is_student:
        pol = Student(ck["prop_dim"], ck["act_dim"]).to(dev)
    else:
        pol = ActorCritic(ck["obs_dim"], ck["act_dim"]).to(dev)
    pol.load_state_dict(ck["model"]); pol.eval()
    env_kw = dict(ck.get("env_kw") or {})          # ablation arms record grip/hand/obj_set; older checkpoints = defaults
    if a.obj_set: env_kw["obj_set"] = a.obj_set
    print("env options", env_kw or "defaults", flush=True)
    e = E.ChopstickEnv(seed=a.seed, render=True, img=IMG, **env_kw); e.spawn_r = a.spawn_r
    if a.from_pinch:
        import pickle; e.start_pool = pickle.load(open(os.path.join(scene.ROOT, "data/pinch_states.pkl"), "rb")); e.p_start_pool = 1.0
    vr = mujoco.Renderer(e.m, 360, 480)
    os.makedirs(a.out, exist_ok=True)
    results, traces, nvid = [], [], {t: 0 for t in scene.OBJ_TYPES}
    full_pool = e.start_pool
    for t in a.objs.split(","):
        e.obj_types = [t]
        if full_pool is not None: e.start_pool = [x for x in full_pool if x["obj"]["t"] == t]
        for k in range(a.episodes):
            e.rng = np.random.default_rng(1000 * scene.OBJ_TYPES.index(t) + k + a.seed)
            o = e.reset(); h = None; done = False; frames = []; tr = []
            while not done:
                with torch.no_grad():
                    if is_student:
                        im = torch.tensor(e.render_cams(), device=dev)[None, None]; pr = torch.tensor(e.proprio(), dtype=torch.float32, device=dev)[None, None]
                        act, h = pol(im, pr, h); act = act[0, 0]
                    else:
                        act = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0]
                o, r, done, info = e.step(act.clamp(-1, 1).cpu().numpy())
                f = e.contact_forces(); ob = e.objs[e.obj][0]
                tr.append(dict(t=e.t * E.CTRL_DT, f_upper=float(f[0]), f_lower=float(f[1]), f_hand_obj=float(f[2]), f_table=float(f[3]),
                               lift_cm=float(100 * (e.d.xpos[ob][2] - e.obj_rest)), stick_slip_mm=float(1000 * e.stick_offsets().max())))
                if nvid[t] < a.videos and e.t % 2 == 0:
                    vr.update_scene(e.d, hero_cam(e)); fr = vr.render()[:, :, ::-1].copy()
                    cams = [cv2.resize(c[:, :, ::-1], (120, 120), interpolation=cv2.INTER_NEAREST) for c in e.render_cams()]
                    fr = np.vstack([fr, np.hstack(cams)])
                    cv2.putText(fr, f"{t}  t={e.t * E.CTRL_DT:4.1f}s  F_up={f[0]:.2f}N F_lo={f[1]:.2f}N lift={tr[-1]['lift_cm']:.1f}cm", (8, 20), 0, 0.45, (255, 255, 255), 1)
                    frames.append(fr)
            info = {k: (float(v) if not isinstance(v, str) else v) for k, v in info.items()}
            results.append(info)
            if info["success"] and len([x for x in traces if x["obj"] == t]) < 2: traces.append(dict(obj=t, size_mm=1000 * info["size"], trace=tr))
            if frames and (info["success"] or k >= a.episodes - 1 or nvid[t] < a.videos):
                if True:
                    p = os.path.join(a.out, f"{t}_{k}_{'success' if info['success'] else 'fail'}.webm")
                    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"VP80"), 12, (frames[0].shape[1], frames[0].shape[0]))
                    for fr in frames: w.write(fr)
                    w.release(); nvid[t] += 1
        sub = [r for r in results if r["obj"] == t]
        print(f"{t:9s} success {np.mean([r['success'] for r in sub]):.2f}  drop_cs {np.mean([r['drop_cs'] for r in sub]):.2f}  drop_obj {np.mean([r['drop_obj'] for r in sub]):.2f}"
              f"  lift {100 * np.mean([r['max_lift'] for r in sub]):.1f}cm  pinch {np.mean([r['f_pinch'] for r in sub]):.2f}N  peak {np.mean([r['fmax'] for r in sub]):.2f}N", flush=True)
    summary = dict(ckpt=a.ckpt, env_kw=env_kw, kind="student" if is_student else "teacher", episodes=len(results),
                   success=float(np.mean([r["success"] for r in results])), drop_chopstick=float(np.mean([r["drop_cs"] for r in results])),
                   drop_object=float(np.mean([r["drop_obj"] for r in results])),
                   per_object={t: dict(success=float(np.mean([r["success"] for r in results if r["obj"] == t])),
                                       drop_object=float(np.mean([r["drop_obj"] for r in results if r["obj"] == t])),
                                       drop_chopstick=float(np.mean([r["drop_cs"] for r in results if r["obj"] == t])),
                                       pinch_N=float(np.mean([r["f_pinch"] for r in results if r["obj"] == t])),
                                       peak_N=float(np.mean([r["fmax"] for r in results if r["obj"] == t]))) for t in a.objs.split(",")},
                   episodes_detail=results, traces=traces)
    json.dump(summary, open(os.path.join(a.out, "eval.json"), "w"))
    print("overall success", summary["success"], "drop_cs", summary["drop_chopstick"], "drop_obj", summary["drop_object"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=25); ap.add_argument("--videos", type=int, default=2); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--objs", default=",".join(scene.OBJ_TYPES)); ap.add_argument("--from_pinch", action="store_true"); ap.add_argument("--spawn_r", type=float, default=0.02)
    ap.add_argument("--obj_set", default="", choices=["", "small", "medium"], help="override the checkpoint's object set")
    main(ap.parse_args())
