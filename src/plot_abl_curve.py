"""Grip x hand ablation: evaluated success of every saved checkpoint vs training steps (reads runs/abl_curve/*/eval.json)."""
import os, glob, json, csv, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUN = {"A": "abl_A_current_open", "B": "abl_B_textbook_open", "C": "abl_C_textbook_fixed", "D": "abl_D_current_fixed"}
LABEL = {"A": "A: palm-crossing grip, free fingers", "B": "B: textbook grip, free fingers",
         "C": "C: textbook grip, fixed fingers", "D": "D: palm-crossing grip, fixed fingers"}
COLOR = {"A": "#2a6fdb", "B": "#9a9a9a", "C": "#e07b00", "D": "#1f9e6e"}


def steps_of(arm):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "runs", RUN[arm], "train_log.csv"))))
    return {int(r["iter"]): int(r["steps"]) for r in rows}, int(rows[-1]["iter"])


def curve(arm, objset):
    st, last = steps_of(arm); pts = []
    for f in glob.glob(os.path.join(ROOT, "runs", "abl_curve", f"{arm}_{objset}_*", "eval.json")):
        tag = os.path.basename(os.path.dirname(f)).rsplit("_", 1)[1]
        it = last if tag == "last" else int(tag)
        s = st.get(it, st[min(st, key=lambda k: abs(k - it))])
        d = json.load(open(f)); pts.append((s / 1e6, 100 * d["success"], d.get("episodes", 100)))
    return sorted(set(pts))


fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, objset, title in zip(axes, ["small", "medium"], ["Small objects (trained on)", "Medium objects (never trained on)"]):
    for arm in "ABCD":
        pts = curve(arm, objset)
        if not pts: continue
        x, y, n = zip(*pts)
        ax.plot(x, y, "-o", ms=3, lw=1.8, color=COLOR[arm], label=LABEL[arm])
        ci = [196 * math.sqrt(max(p / 100 * (1 - p / 100), 1e-4) / k) for p, k in zip(y, n)]   # ~95% normal CI, in %
        ax.fill_between(x, [a - c for a, c in zip(y, ci)], [a + c for a, c in zip(y, ci)], color=COLOR[arm], alpha=0.12, lw=0)
    ax.set_title(title); ax.set_xlabel("Training environment steps (millions)"); ax.set_xlim(0, 10.2); ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Evaluated success rate (%)\n100 episodes per checkpoint: 25 x 4 objects, seed 7")
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle("Grip x hand ablation: success of every saved checkpoint (every 50 PPO iterations)")
fig.tight_layout()
out = os.path.join(ROOT, "runs", "abl_curve", "grip_ablation_curve.png"); fig.savefig(out, dpi=150); print(out)
