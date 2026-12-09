"""Render a typing checkpoint on fixed typing-test prompts: one video per prompt plus a contact sheet and a JSON summary.

  python src/typing_render.py --ckpt runs/typing_v1/typing_last.pt --out runs/typing_v1/renders/latest
  python src/typing_render.py --loop runs/typing_v1 --every 20      # re-render the newest checkpoint every 20 minutes
"""
import os, sys, json, time, glob, argparse, numpy as np, cv2, torch, mujoco
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
import typing_env as TE

# fixed evaluation prompts: two words, a letter string, a mixed line (same every render so they can be compared)
PROMPTS = ["the", "and you", "fjdk", "time sky", "qzx pal", "hello world"]
W, H = 480, 360


def overlay(img, prompt, pos, typed, info_line):
    img = np.ascontiguousarray(img); y = 26
    cv2.rectangle(img, (0, 0), (img.shape[1], 62), (20, 18, 16), -1)
    x = 10
    for i, c in enumerate(prompt):
        col = (110, 200, 110) if i < pos else ((60, 120, 255) if i == pos else (225, 225, 225))
        ch = "_" if c == " " else c
        cv2.putText(img, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA); x += 17
    cv2.putText(img, "typed: " + typed.replace(" ", "_")[-28:], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(img, info_line, (img.shape[1] - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return img


def run_prompt(env, pol, dev, prompt, r, video_path=None, max_s=None):
    o = env.reset(prompt=prompt); frames = []; done = False; info = None
    max_steps = int((max_s or (1.5 * len(prompt) + 2)) / TE.DT_CTRL)
    for t in range(max_steps):
        with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32, device=dev)[None])[0].clamp(-1, 1).cpu().numpy()
        o, rew, done, info = env.step(a)
        if video_path and t % 2 == 0:
            ims = env.render_frame(r)
            T = env.t * TE.DT_CTRL; line = f"t {T:4.1f}s  wpm {12 * env.pos / max(T, 1e-6):4.1f}  wrong {env.n_wrong}"
            frames.append(overlay(np.concatenate([cv2.resize(i, (W, H)) for i in ims], 1), prompt, env.pos, "".join(env.typed), line))
        if done: break
    if info is None:
        T = env.t * TE.DT_CTRL
        info = dict(complete=0.0, chars=len(prompt), correct=env.pos, frac=env.pos / len(prompt), presses=env.n_press, wrong=env.n_wrong,
                    accuracy=env.pos / env.n_press if env.n_press else 0.0, wpm=12 * env.pos / T, typed="".join(env.typed))
    if video_path and frames:
        vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"VP80"), 25, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    return info, frames


def render(ckpt, out):
    os.makedirs(out, exist_ok=True); dev = torch.device("cpu")
    from flick_games import load_policy
    pol = load_policy(ckpt, dev); ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    env = TE.TypingEnv(seed=123, render=True, reward_v=ck.get("reward_v", "t1")); r = mujoco.Renderer(env.m, H, W)
    res = []; sheet = []
    for i, p in enumerate(PROMPTS):
        info, frames = run_prompt(env, pol, dev, p, r, os.path.join(out, f"p{i}_{p.replace(' ', '_')}.webm"))
        res.append(dict(prompt=p, **{k: (float(v) if isinstance(v, (float, np.floating, int)) else v) for k, v in info.items()}))
        if frames:
            idx = np.linspace(0, len(frames) - 1, 4).astype(int)
            sheet.append(np.concatenate([cv2.resize(frames[j], (frames[j].shape[1] // 2, frames[j].shape[0] // 2)) for j in idx], 1))
    if sheet:
        wmax = max(s.shape[1] for s in sheet)
        sheet = [np.pad(s, ((0, 0), (0, wmax - s.shape[1]), (0, 0))) for s in sheet]
        cv2.imwrite(os.path.join(out, "sheet.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = dict(ckpt=ckpt, iter=ck.get("iter"), steps=ck.get("steps"), tokens=ck.get("tokens"), results=res,
                complete=float(np.mean([x["complete"] for x in res])), accuracy=float(np.mean([x["accuracy"] for x in res])),
                correct_chars=int(sum(x["correct"] for x in res)), total_chars=int(sum(len(x["prompt"]) for x in res)))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"rendered iter {summ['iter']}: {summ['correct_chars']}/{summ['total_chars']} chars, complete {summ['complete']:.2f}, "
          f"accuracy {summ['accuracy']:.2f}", flush=True)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--loop"); ap.add_argument("--every", type=float, default=20)
    a = ap.parse_args()
    if a.loop:      # periodic renders while training runs: newest typing_XXXXX.pt every N minutes, until the run stops writing
        done = set()
        while True:
            cks = sorted(glob.glob(os.path.join(a.loop, "typing_[0-9]*.pt")))
            if cks and cks[-1] not in done:
                ck = cks[-1]; done.add(ck); it = os.path.basename(ck)[7:12]
                try: render(ck, os.path.join(a.loop, "renders", f"it{it}"))
                except Exception as e: print("render failed", ck, e, flush=True)
            last = os.path.join(a.loop, "typing_last.pt")
            if os.path.exists(last) and time.time() - os.path.getmtime(last) > 600: break
            time.sleep(a.every * 60)
    else: render(a.ckpt, a.out)
