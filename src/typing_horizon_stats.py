"""Statistics for the long-horizon typing test (src/typing_horizon.py).

Trials are NOT iid Bernoulli: lengths change by a staircase (each length depends on the previous outcome), a 1000-word trial
is not the same experiment as a 100-word one, and trials within one text sequence share its style. So a binomial CI on
"share of trials completed" answers no useful question. Instead each trial is read as time-to-event data on a word axis:
  - a failed trial = an event at the word where it stalled (exposure = words typed before the stall);
  - a completed trial = right-censored at its length (exposure = all its words, no event).
Models, from the simplest:
  1. Constant hazard (exponential/geometric): lambda = failures per word typed. MLE = events / exposure, exact Poisson
     (Garwood) CI. The likelihood does not depend on how trial lengths were chosen (the staircase uses only past outcomes),
     so the adaptive design needs no correction. Derived: mean words between failures 1/lambda, P(finish N words) = exp(-lambda N).
  2. Is the hazard constant? (the real "arbitrary horizon" question): Weibull shape k with a likelihood-ratio test of k = 1,
     and events/exposure per 100-word position bin. k ~ 1: rare random slips, so any length is reachable with P = exp(-lambda N).
     k > 1: the policy degrades the longer it types (drift), so there is a horizon.
  3. Dependence between trials: cluster bootstrap over sequences (resample whole sequences), and a gamma-Poisson
     (negative-binomial) check for extra between-sequence variation; prose vs random words as a rate ratio.
usage: python src/typing_horizon_stats.py runs/horizon_t4 [runs/horizon_t3 ...]  -> report.md, survival.png in the first dir
"""
import os, sys, json, numpy as np
from scipy import stats, optimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def load(d):
    """d: a run dir, or several joined by commas (one model's runs on different text sources)"""
    Js = [json.load(open(os.path.join(x, "trials.json"))) for x in d.split(",")]
    J = dict(ckpt=Js[0]["ckpt"]); T = [t for j in Js for t in j["trials"]]
    for t in T:
        t["event"] = 0 if t["complete"] else 1
        t["expo"] = t["words"] if t["complete"] else max(t["words_typed"], 0.5)   # a stall on word 0 still counts half a word
    return J, T


def garwood(e, w, a=0.05):
    lo = stats.chi2.ppf(a / 2, 2 * e) / 2 if e > 0 else 0.0
    hi = stats.chi2.ppf(1 - a / 2, 2 * e + 2) / 2
    return e / w, lo / w, hi / w


def weibull(T):
    """MLE of Weibull (k, scale) with right censoring on words; LR test of k = 1"""
    x = np.array([t["expo"] for t in T], float); d = np.array([t["event"] for t in T])
    if d.sum() == 0: return None
    def nll(p):
        k, s = np.exp(p); z = (x / s) ** k
        return -np.sum(d * (np.log(k / s) + (k - 1) * np.log(x / s)) - z)
    r = optimize.minimize(nll, [0.0, np.log(x.mean() * 5)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    k, s = np.exp(r.x); lam = d.sum() / x.sum(); nll1 = -(d.sum() * np.log(lam) - lam * x.sum())
    lr = 2 * (nll1 - r.fun); p = 1 - stats.chi2.cdf(max(lr, 0), 1)
    # profile-likelihood 95% CI for k
    def prof(lk):
        return optimize.minimize_scalar(lambda ls: nll([lk, ls]), bounds=(-5, 15), method="bounded").fun
    grid = np.linspace(np.log(k) - 2.5, np.log(k) + 2.5, 201); pr = np.array([prof(g) for g in grid])
    ok = grid[pr - r.fun <= 1.92]
    return dict(k=k, scale=s, lr=lr, p=p, k_lo=float(np.exp(ok.min())), k_hi=float(np.exp(ok.max())))


def bins(T, width=100):
    """events and exposure per word-position bin (a trial contributes exposure to every bin it reached)"""
    top = int(max(t["expo"] for t in T) // width + 1); E = np.zeros(top); W = np.zeros(top)
    for t in T:
        x = t["expo"]
        for b in range(top):
            W[b] += np.clip(x - b * width, 0, width)
        if t["event"]: E[min(int(x // width), top - 1)] += 1
    return E, W


def cluster_boot(T, n=5000, seed=0):
    rng = np.random.default_rng(seed); seqs = sorted({t["seq"] for t in T})
    by = {s: (sum(t["event"] for t in T if t["seq"] == s), sum(t["expo"] for t in T if t["seq"] == s)) for s in seqs}
    out = []
    for _ in range(n):
        pick = rng.choice(seqs, len(seqs)); e = sum(by[s][0] for s in pick); w = sum(by[s][1] for s in pick); out.append(e / w)
    return np.percentile(out, [2.5, 97.5]), by


def overdispersion(by):
    """Pearson chi-square of per-sequence counts against a common rate (Poisson with exposure); > df suggests extra variation"""
    e = np.array([v[0] for v in by.values()], float); w = np.array([v[1] for v in by.values()], float)
    lam = e.sum() / w.sum(); mu = lam * w
    if lam == 0: return None
    x2 = float(np.sum((e - mu) ** 2 / mu)); df = len(e) - 1
    return dict(chi2=x2, df=df, p=1 - stats.chi2.cdf(x2, df), phi=x2 / df)


def km(T):
    """Kaplan-Meier survival over words"""
    x = np.array([t["expo"] for t in T]); d = np.array([t["event"] for t in T]); o = np.argsort(x); x, d = x[o], d[o]
    S, xs, ss = 1.0, [0], [1.0]; n = len(x)
    for i in range(n):
        if d[i]: S *= 1 - 1 / (n - i); xs.append(x[i]); ss.append(S)
    xs.append(x.max()); ss.append(S); return np.array(xs), np.array(ss)


def staircase_threshold(T):
    """psychophysics-style: mean length at reversals (success->fail or fail->success), per sequence then pooled"""
    out = []
    for s in sorted({t["seq"] for t in T}):
        R = [t for t in T if t["seq"] == s]; rev = [R[i]["words"] for i in range(1, len(R)) if R[i]["complete"] != R[i - 1]["complete"]]
        if rev: out += rev
    return (float(np.mean(out)), len(out)) if out else (None, 0)


def report(d, name):
    J, T = load(d); E = sum(t["event"] for t in T); W = sum(t["expo"] for t in T)
    lam, lo, hi = garwood(E, W); L = []
    p = lambda s: L.append(s)
    strict = sum(t["complete"] and t["accuracy"] >= 0.95 for t in T)
    p(f"## {name}  (`{J['ckpt']}`)\n")
    p(f"- {len(T)} trials in {len({t['seq'] for t in T})} sequences, {W:,.0f} words typed, {E} stalls; "
      f"{sum(t['complete'] for t in T)} trials completed ({strict} also with accuracy >= 0.95); "
      f"longest completed trial {max([t['words'] for t in T if t['complete']] or [0])} words.")
    p(f"- mean accuracy {np.mean([t['accuracy'] for t in T]):.4f}, mean speed {np.mean([t['wpm'] for t in T]):.0f} wpm, "
      f"touch-typing finger {np.nanmean([t['finger_ok'] for t in T]):.3f}")
    if E == 0:
        p(f"- **No stalls.** Failure rate < {3 / W * 1000:.3f} per 1000 words (95% one-sided, rule of three); "
          f"P(finish 1000 words) > {np.exp(-3 / W * 1000):.3f}, P(finish 5000) > {np.exp(-3 / W * 5000):.3f}.")
    else:
        p(f"- **Failure rate** {lam * 1000:.3f} per 1000 words (exact Poisson 95% CI {lo * 1000:.3f}-{hi * 1000:.3f}); "
          f"mean words between stalls {1 / lam:,.0f} ({1 / hi:,.0f}-{1 / lo if lo > 0 else np.inf:,.0f}).")
        cb, by = cluster_boot(T)
        p(f"- cluster bootstrap over sequences (handles dependence within a sequence): {cb[0] * 1000:.3f}-{cb[1] * 1000:.3f} per 1000 words.")
        for N in (100, 500, 1000, 2000):
            p(f"  - P(finish {N} words) = {np.exp(-lam * N):.3f} (CI {np.exp(-hi * N):.3f}-{np.exp(-lo * N):.3f})")
        od = overdispersion(by)
        if od: p(f"- between-sequence variation: Pearson chi2 {od['chi2']:.1f} on {od['df']} df (p = {od['p']:.2f}, dispersion {od['phi']:.2f}; ~1 = no extra variation).")
        kinds = sorted({t["kind"] for t in T})
        ek = {k: (sum(t['event'] for t in T if t['kind'] == k), sum(t['expo'] for t in T if t['kind'] == k)) for k in kinds}
        if len(kinds) > 1:                  # do the text sources differ? chi-square of stalls against exposure share
            obs = np.array([ek[k][0] for k in kinds]); exp_ = E * np.array([ek[k][1] for k in kinds]) / W
            x2 = float(np.sum((obs - exp_) ** 2 / exp_)); pv = 1 - stats.chi2.cdf(x2, len(kinds) - 1)
            p("- by text source: " + ", ".join(f"{k} {ek[k][0]} stalls / {ek[k][1]:,.0f} words ({1000 * ek[k][0] / ek[k][1]:.2f}/1000)" for k in kinds)
              + f" (chi2 test of equal rates p = {pv:.2f}).")
        wb = weibull(T)
        if wb: p(f"- **constant hazard?** Weibull shape k = {wb['k']:.2f} (95% CI {wb['k_lo']:.2f}-{wb['k_hi']:.2f}); LR test of k = 1: "
                 f"p = {wb['p']:.2f}. {'k > 1: the stall risk grows with length (a horizon).' if wb['k_lo'] > 1 else 'k < 1: early stalls dominate; long runs get safer.' if wb['k_hi'] < 1 else 'Consistent with a constant risk per word: no sign of a horizon.'}")
        Eb, Wb = bins(T)
        p("- stalls per 1000 words by position in the prompt: " + ", ".join(
            f"{100 * i}-{100 * (i + 1)}: {1000 * Eb[i] / Wb[i]:.2f} ({int(Eb[i])}/{Wb[i]:,.0f})" for i in range(len(Eb)) if Wb[i] > 0))
    th, nr = staircase_threshold(T)
    # +100 on success / x0.75 on failure has zero expected drift where p*100 = (1 - p)*0.25*L, i.e. P(finish L) = L / (L + 400)
    if th: p(f"- staircase: mean length at {nr} reversals = {th:,.0f} words. This up/down rule settles where P(finish L) = L/(L+400), "
             f"so at that length it finishes about {th / (th + 400):.0%} of the time (a rough cross-check of the rate model).")
    fails = [t for t in T if not t["complete"]]
    if fails: p("- where it stalled (text around the stop): " + "; ".join(f"`…{t['fail_context']}…` ({t['seq']}, word {t['words_typed']})" for t in fails[:8]))
    return "\n".join(L) + "\n", T


if __name__ == "__main__":
    # args: name=dir[,dir...] (or a bare dir); the report and figure go to the first dir of the first argument
    specs = [x.split("=", 1) if "=" in x else (os.path.basename(x.rstrip("/")), x) for x in sys.argv[1:]]
    dirs = [d for _, d in specs]; out = []; fig, ax = plt.subplots(figsize=(7, 4)); home = dirs[0].split(",")[0]
    cols = ["#1f77b4", "#d62728", "#2ca02c"]
    for i, (name, d) in enumerate(specs):
        txt, T = report(d, name); out.append(txt)
        xs, ss = km(T); ax.step(xs, ss, where="post", color=cols[i % 3], lw=2, label=f"{name} (Kaplan-Meier)")
        E = sum(t["event"] for t in T); W = sum(t["expo"] for t in T)
        if E: g = np.linspace(0, xs.max(), 200); ax.plot(g, np.exp(-E / W * g), "--", color=cols[i % 3], lw=1, label=f"{name} constant-hazard fit")
    ax.set_xlabel("words typed"); ax.set_ylabel("P(no stall yet)"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Long-horizon typing: survival over words")
    fig.tight_layout(); fig.savefig(os.path.join(home, "survival.png"), dpi=130)
    open(os.path.join(home, "report.md"), "w").write("# Long-horizon typing test\n\n" + "\n".join(out))
    print("\n".join(out))
