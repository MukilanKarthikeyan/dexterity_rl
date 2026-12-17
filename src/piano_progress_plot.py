"""Progress figure for the robot pianist, p1 onward: training curves and evaluation scores of every run, one gruvbox colour
per version, so reports show where each version got stuck. Rerun after a new run to add it.

  python src/piano_progress_plot.py            # -> reports/piano/progress.png and .svg
"""
import os, csv, json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "reports/piano")
BG, BG1, FG, FG4 = "#282828", "#3c3836", "#ebdbb2", "#a89984"                     # gruvbox dark
# version -> colour, runs as (folder, hour offset within the version, line style), one-line summary for the legend
V = [("p1", "#928374", [("piano_v1", 0, "-")], "RoboPianist reward, unweighted keys"),
     ("p2", "#b16286", [("piano_v2", 0, "-")], "weighted keys + strike reward: learned to hover"),
     ("p3", "#458588", [("piano_v3", 0, "-"), ("piano_v3_cont", 8, "--")], "silence not paid; exercises; dashed = +8 h"),
     ("p3 Twinkle", "#689d6a", [("piano_v3_twinkle", 0, "-")], "one piece only: memorises (0.75)"),
     ("p4", "#d79921", [("piano_v4", 0, "-"), ("piano_v4c", 22 / 60, "-")], "typing ports, score's finger, 30% real music"),
     ("p5", "#d65d0e", [("piano_v5", 0, "-")], "from p4: 60% real music, curriculum bar 0.4"),
     ("p6", "#fb4934", [("piano_v6", 0, "-"), ("piano_v6r", 165, "--")], "notes as a list in the wrist frame, 2 s ahead")]


def log(run):
    p = os.path.join(ROOT, "runs", run, "train_log.csv")
    if not os.path.exists(p): return None
    R = list(csv.DictReader(open(p)))
    return {k: np.array([float(r[k] or "nan") for r in R]) for k in R[0]} if R else None


def smooth(y, w):
    if len(y) <= w: return y
    c = np.convolve(np.nan_to_num(y), np.ones(w) / w, "valid"); return np.r_[np.full(w - 1, np.nan), c]


def renders(run, L):
    pts = []
    for s in glob.glob(os.path.join(ROOT, "runs", run, "renders", "*", "summary.json")):
        j = json.load(open(s)); it = j.get("iter")
        if it is None or L is None: continue
        h = np.interp(it, L["iter"], L["time_min"]) / 60
        pts.append((h, j["mean_f1"], j.get("heldout_f1")))
    return sorted(pts)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": BG1, "axes.labelcolor": FG, "text.color": FG,
                         "xtick.color": FG4, "ytick.color": FG4, "grid.color": BG1, "font.size": 9, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6)); ax = ax.ravel()
    T = ["Training F1 (practice mix, smoothed)", "Test F1: RoboPianist's 8 pieces (renders)", "Test F1: 4 held-out real-music excerpts",
         "Value loss (log)", "Policy loss (smoothed)", "Action noise std"]
    for a, t in zip(ax, T): a.set_title(t, color=FG, loc="left"); a.grid(True, lw=0.6); a.set_xlabel("hours of training in the version")
    for name, col, runs, desc in V:
        first = True
        for run, off, ls in runs:
            L = log(run)
            if L is None: continue
            h = L["time_min"] / 60 + off; w = max(5, len(h) // 60)
            lab = f"{name}: {desc}" if first else None; first = False
            ax[0].plot(h, smooth(L["f1"], w), color=col, ls=ls, lw=1.6, label=lab)
            ax[3].plot(h, smooth(L["value_loss"], w), color=col, ls=ls, lw=1.2); ax[3].set_yscale("log")
            ax[4].plot(h, smooth(L["policy_loss"], w), color=col, ls=ls, lw=1.2)
            ax[5].plot(h, L["std"], color=col, ls=ls, lw=1.2)
            P = renders(run, L)
            if P:
                ax[1].plot([p[0] + off for p in P], [p[1] for p in P], "o" + ls, color=col, ms=3.5, lw=1.2)
                H = [(p[0] + off, p[2]) for p in P if p[2] is not None]
                if H: ax[2].plot(*zip(*H), "o" + ls, color=col, ms=3.5, lw=1.2)
    for a in ax[:3]: a.set_ylim(0, 0.85)
    # where each version got stuck
    notes = [(ax[0], 4.6, 0.12, "p2 hovered: 0.5/step paid\nfor silence (idle = 235/piece)"),
             (ax[0], 9.0, 0.58, "p3 climbs slowly to ~0.5\non exercises (training mix)"), (ax[0], 10.3, 0.27, "p4/p5 plateau ~0.37-0.42;\np5 reached level 1 only at 5.5 h"),
             (ax[2], 6.2, 0.36, "best ~0.30; every run\ndeclines late"), (ax[1], 1.0, 0.60, "Twinkle-only memorises it (0.75 train)\nbut scores 0.10 on the 8 pieces")]
    for a, x, y, t in notes: a.annotate(t, (x, y), fontsize=8, color=FG4, ha="left")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Robot pianist: every version so far. F1 = right keys down at the right time (0-1). Bottleneck since p3: sight-reading new music",
                 color=FG, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    for ext in ("png", "svg"): fig.savefig(os.path.join(OUT, f"progress.{ext}"), dpi=150)
    print("wrote", os.path.join(OUT, "progress.png"))


if __name__ == "__main__": main()
