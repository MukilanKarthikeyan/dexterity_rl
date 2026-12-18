"""Long-horizon typing test: can a typing policy keep going for an arbitrary number of words?

Preferred: --zen (run to failure). Each trial types fresh text until the hands stall (or a cap), so every trial yields an
exact words-to-stall (or a censored run); this is the most informative design per word typed. The staircase below was the
first version and is kept for comparison.

Adaptive staircase per text sequence (each trial types a FRESH chunk of that sequence, from a fresh reset):
  start at 100 words; complete -> next trial +100 words; fail -> next trial 3/4 of the failed length (rounded to 10 words).
A trial FAILS when the episode ends before the prompt is finished (the env ends an episode after 1.5 s without a correct
character: the policy has stalled, lost its place or drifted off the keys). Wrong keystrokes alone do not end a trial;
accuracy is recorded per trial, and a stricter criterion (complete and accuracy >= 0.95) is reported alongside.

Sequences: S prose sequences (held-out typing-test passages, data/typing_corpus_test.txt, reshuffled and repeated) and
S random-word sequences (seeded draws from typing_env.WORDS). Every trial records where it failed (characters and words
typed), so the analysis (src/typing_horizon_stats.py) can treat words as exposure, not trials as coin flips.

usage: python src/typing_horizon.py --ckpt checkpoints/typing/typing-t4-touch.pt --out runs/horizon_t4 --seqs 6 --trials 12
"""
import os, sys, json, time, argparse, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typing_env as TE
from ppo import ActorCritic


class Stream:
    """an endless word stream; each trial takes the next n words"""
    def __init__(self, kind, seed):
        self.kind, self.rng, self.buf = kind, np.random.default_rng(seed), []
        self.passages = [l.split() for l in open(os.path.join(TE._D, "typing_corpus_test.txt")).read().splitlines() if l.strip()]
        if kind == "story":                     # data/typing_stories.txt: original stories, never trained on; story `seed % n` first
            raw = [b for b in open(os.path.join(TE._D, "typing_stories.txt")).read().split("\n\n") if b.strip() and not b.startswith("#")]
            clean = lambda b: "".join(c if c.isalpha() and c.isascii() else " " for c in b.lower()).split()
            self.passages = [clean(b) for b in raw]; first = seed % len(self.passages)
            self.buf = list(self.passages[first])
        if kind == "storyfull":                 # the same stories as written: capitals, digits, punctuation (full-keyboard t5 only)
            raw = [b for b in open(os.path.join(TE._D, "typing_stories.txt")).read().split("\n\n") if b.strip() and not b.startswith("#")]
            self.passages = [b.split() for b in raw]; self.buf = list(self.passages[seed % len(self.passages)])
        if kind == "prosefull":                 # held-out prose given sentence case, commas, full stops and the odd ; : ? !
            R = self.rng; out = []
            for P in self.passages:
                cap = True
                for j, w in enumerate(P):
                    w = w.capitalize() if cap else w; cap = False
                    if j == len(P) - 1 or R.random() < 0.08: w += str(R.choice(list(".....?!"))); cap = True
                    elif R.random() < 0.07: w += str(R.choice(list(",,,,;:")))
                    out.append(w)
                out[-1] = out[-1].rstrip(",;:"); out[-1] += "" if out[-1][-1] in ".?!" else "."
                self.passages[self.passages.index(P)] = out; out = []
        if kind == "mixed":                     # generated like t5 training prompts: words, capitals, numbers, prices, symbols, doubled letters
            from types import SimpleNamespace
            self.gen = SimpleNamespace(rng=self.rng, n_tokens=500, p_passage=0.0)

    def take(self, n):
        while len(self.buf) < n:
            if self.kind == "mixed":
                self.buf += TE.TypingEnv.make_prompt_full(self.gen).split()
            elif self.kind in ("prose", "story", "storyfull", "prosefull"):
                for i in self.rng.permutation(len(self.passages)): self.buf += self.passages[i]
            else:
                self.buf += [str(w) for w in self.rng.choice(TE.WORDS, 500)]
        out, self.buf = self.buf[:n], self.buf[n:]
        return " ".join(out)


def run_seq(job):
    ckpt, kind, idx, trials, start, step, shrink, seed_base, zen, cap, budget = job
    torch.set_num_threads(1)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pol = ActorCritic(ck["obs_dim"], ck["act_dim"]); pol.load_state_dict(ck["model"]); pol.eval()
    env = TE.TypingEnv(seed=seed_base + idx, reward_v=ck.get("reward_v", "t2"))
    st = Stream(kind, seed_base + 1000 * (kind == "words") + 2000 * (kind in ("story", "storyfull")) + 3000 * (kind == "mixed") + idx); L = cap if zen else start; rows = []
    used = 0
    for k in range(10 ** 6 if zen else trials):
        if zen and used >= budget: break
        text = st.take(L); o = env.reset(prompt=text); done = False; t0 = time.time()
        while not done:
            with torch.no_grad(): a = pol.act_mean(torch.tensor(o, dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
            o, r, done, info = env.step(a)
        pos = int(info["correct"]); words_done = text[:pos].count(" ") + (1 if pos >= len(text) else 0)
        ok = bool(info["complete"])
        rows.append(dict(seq=f"{kind}{idx}", kind=kind, trial=k, words=L, chars=len(text), chars_typed=pos, words_typed=words_done,
                         complete=ok, accuracy=round(float(info["accuracy"]), 4), wpm=round(float(info["wpm"]), 1),
                         wrong=int(info["wrong"]), finger_ok=round(float(info.get("finger_ok", np.nan)), 3),
                         fail_context=None if ok else text[max(0, pos - 25):pos + 15], wall_s=round(time.time() - t0, 1)))
        print(f"{kind}{idx} trial {k}: {L} words -> {'OK ' if ok else 'FAIL'} typed {words_done}/{L} words, "
              f"acc {info['accuracy']:.3f}, {info['wpm']:.0f} wpm", flush=True)
        used += words_done
        if not zen: L = L + step if ok else max(10, int(round(shrink * L / 10.0)) * 10)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", type=int, default=6, help="sequences per kind (prose, words)"); ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--start", type=int, default=100); ap.add_argument("--step", type=int, default=100); ap.add_argument("--shrink", type=float, default=0.75)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zen", action="store_true", help="zen mode: every trial types until it stalls (or reaches --cap words), "
                    "fresh text each time, until the sequence has typed --budget words")
    ap.add_argument("--cap", type=int, default=5000); ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--kinds", default="prose,words", help="any of prose (held-out corpus), words (random common words), story (data/typing_stories.txt); full keyboard (t5): "
                    "storyfull (stories as written), prosefull (held-out prose with sentence case and punctuation), mixed (generated like t5 prompts)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(a.ckpt, kind, i, a.trials, a.start, a.step, a.shrink, a.seed, a.zen, a.cap, a.budget) for kind in a.kinds.split(",") for i in range(a.seqs)]
    with Pool(min(a.jobs, len(jobs))) as p: rows = [r for rs in p.map(run_seq, jobs) for r in rs]
    json.dump(dict(ckpt=a.ckpt, args=vars(a), trials=rows), open(os.path.join(a.out, "trials.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "trials.json"), len(rows), "trials")
