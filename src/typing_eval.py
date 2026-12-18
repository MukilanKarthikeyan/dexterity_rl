"""Standard typing evaluation: every checkpoint, the same held-out passages, several seeds, one protocol.

Tests (all text held out: never used as a training prompt)
  prose   12 passages of data/typing_corpus_test.txt, lower-case letters and spaces, 2052 characters. Every model can type it.
  story   the opening ~170 characters (cut at a word boundary) of each of the 12 original stories in data/typing_stories.txt,
          as written: capitals, digits and punctuation, 2036 characters. Full-keyboard (t5) models only.

Protocol, per (checkpoint, test, seed)
  - env = TypingEnv(seed, reward_v of the checkpoint); each passage starts from env.reset(prompt=passage): both hands at
    the ready pose. The simulator and the policy are deterministic, so seed 0 is THE result (any machine, any run: the
    same keystrokes). Seeds 1..S-1 are a robustness check: after each reset both wrists are moved by an offset drawn
    from N(0, 4 mm) per axis (x, y, z; the wrist targets move with them), from that seed's random stream.
    (TypingEnv.reset's own wrist jitter is overwritten by its ready-pose loop, so training always started from the same pose.)
  - the policy acts deterministically (mean action, no sampling) at 50 Hz; physics at 500 Hz.
  - a passage ends when it is finished, after 1.5 s without a correct character (a stall), or at 1.2 s per character + 5 s.
    A stall does not stop the test: the next passage starts fresh.
  - a key registers when its cap is pushed 2.0 mm down (of 4 mm travel; spring 275 N/m) and re-arms above 1.2 mm.
    A wrong key does not advance the prompt (no backspace): the hands must then press the right key.
Metrics (summed over the 12 passages, then mean and range over seeds)
  characters correct / characters in the test; passages finished; accuracy = correct characters / key presses
  (Shift presses not counted); wpm = (correct characters / 5) / minutes, timed from each passage's start to its end;
  correct finger = share of correct characters pressed by the touch-typing finger (the fingertip nearest the key when it
  registers; space: either thumb; shifted characters also need the opposite hand's Shift); posture = mean squared finger
  action over all 10 fingers and all steps (0 = the relaxed ready pose, 1 = every finger at the edge of its action range).

usage: python src/typing_eval.py --out reports/typing/eval.json --seeds 5 --jobs 3 name=ckpt [name=ckpt ...]
"""
import os, sys, json, argparse, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")
import typing_env as TE
from ppo import ActorCritic

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def passages(test):
    if test == "prose":
        return [" ".join(l.split()) for l in open(os.path.join(D, "typing_corpus_test.txt")) if l.strip()]
    st = [" ".join(b.split()) for b in open(os.path.join(D, "typing_stories.txt")).read().split("\n\n") if b.strip() and not b.startswith("#")]
    return [b[:b.rfind(" ", 0, 175)] for b in st]          # identical to typing_render.typing_test for t5


def run(job):
    name, ckpt, test, seed = job
    torch.set_num_threads(1)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); rv = ck.get("reward_v", "t1")
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    env = TE.TypingEnv(seed=seed, reward_v=rv)
    if not env.full: env.reward_v = "t4"     # count finger and posture for every model (affects only the reward, not obs or dynamics)
    per = []; R = np.random.default_rng(1000 + seed); m, d = env.m, env.d
    for p in passages(test):
        o = env.reset(prompt=p); info = None
        if seed > 0:                          # robustness: offset both wrists (and their position targets) by N(0, 4 mm)
            for sd in "lr":
                for j, a_ in zip(("wx", "wy", "wz"), env.wrist_a[sd][:3]):
                    dq = R.normal(0, 0.004); d.qpos[m.joint(f"{sd}_{j}").qposadr[0]] += dq; d.ctrl[a_] += dq
            import mujoco; mujoco.mj_forward(m, d); o = env.obs()
        for _ in range(int((1.2 * len(p) + 5) / TE.DT_CTRL)):
            with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
            o, r, done, info = env.step(a)
            if done: break
        T = env.t * TE.DT_CTRL
        per.append(dict(chars=len(p), correct=int(env.pos), presses=int(env.n_press), wrong=int(env.n_wrong), seconds=T,
                        complete=int(env.pos >= len(p)), finger_ok=int(env.n_finger_ok), posture_sum=float(env.ep["posture"]), steps=int(env.t),
                        stalled_at=None if env.pos >= len(p) else p[max(0, env.pos - 20):env.pos] + "|" + p[env.pos:env.pos + 10]))
    S = lambda k: sum(x[k] for x in per)
    return dict(name=name, ckpt=ckpt, reward_v=rv, test=test, seed=seed, chars=S("chars"), correct=S("correct"), presses=S("presses"),
                wrong=S("wrong"), seconds=S("seconds"), finished=S("complete"), passages=len(per),
                accuracy=S("correct") / max(S("presses"), 1), wpm=12 * S("correct") / S("seconds"), finger_ok=S("finger_ok") / max(S("correct"), 1),
                posture=S("posture_sum") / max(S("steps"), 1), stalls=[x["stalled_at"] for x in per if x["stalled_at"]], per_passage=per)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(); jobs = []
    for m in a.models:
        name, ck = m.split("=", 1); full = torch.load(ck, map_location="cpu", weights_only=False).get("reward_v") == "t5"
        jobs += [(name, ck, t, s) for t in (("prose", "story") if full else ("prose",)) for s in range(a.seeds)]
    old = json.load(open(a.out))["runs"] if os.path.exists(a.out) else []
    have = {(r["name"], r["test"], r["seed"]) for r in old}; jobs = [j for j in jobs if (j[0], j[2], j[3]) not in have]
    with Pool(a.jobs) as p:
        rows = old
        for r in p.imap_unordered(run, jobs):
            rows.append(r); print(f"{r['name']:12s} {r['test']:5s} seed {r['seed']}: {r['correct']}/{r['chars']} chars, {r['finished']}/{r['passages']} "
                                  f"finished, acc {r['accuracy']:.4f}, {r['wpm']:.1f} wpm, finger {r['finger_ok']:.3f}, posture {r['posture']:.3f}", flush=True)
            json.dump(dict(protocol=__doc__, runs=rows), open(a.out, "w"), indent=1)
    print("wrote", a.out, len(rows), "runs")
