"""Precision vs recall of every trained piano model on the full-tempo benchmark (RP1M's 20 songs, 27.5 s, as written and
Wuji-adapted), with the Pareto frontier drawn. Reads reports/piano/bench/*.json (written by piano_bench.py eval).
  python src/piano_pareto_plot.py  ->  reports/piano/pareto_precision_recall.png"""
import os, glob, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {  # checkpoint path -> (label, group)
    "runs/piano_v1/piano_last.pt": ("p1", "gen"), "runs/piano_v2/piano_last.pt": ("p2", "gen"),
    "checkpoints/pianist/piano-p3.pt": ("p3", "gen"), "checkpoints/pianist/piano-p3-16h.pt": ("p3-16h", "gen"),
    "checkpoints/pianist/piano-p3-twinkle.pt": ("p3 Twinkle", "ppo"),
    "runs/piano_v4/piano_last.pt": ("p4 (pre-corpus)", "gen"), "checkpoints/pianist/piano-p4-corpus.pt": ("p4", "gen"),
    "checkpoints/pianist/piano-p5-music.pt": ("p5", "gen"), "runs/piano_v5/piano_22800.pt": ("p5 @22800", "gen"),
    "runs/piano_v6/piano_last.pt": ("p6 (pre-restart)", "gen"), "runs/piano_v6r/piano_09600.pt": ("p6 @9600", "gen"),
    "runs/piano_v6r/piano_13800.pt": ("p6 @13800", "gen"), "runs/piano_v6r/piano_15800.pt": ("p6 @15800", "gen"),
    "runs/piano_v6r/piano_last.pt": ("p6", "gen"),
    "runs/expert_ppo_twinkle/piano_04100.pt": ("PPO Twinkle best", "ppo"), "runs/expert_ppo_twinkle/piano_last.pt": ("PPO Twinkle", "ppo"),
    "runs/expert_ppo_nocturne/piano_04000.pt": ("PPO Nocturne best", "ppo"), "runs/expert_ppo_nocturne/piano_last.pt": ("PPO Nocturne", "ppo"),
    "runs/expert_ppo_nocturne_ws/piano_last.pt": ("PPO Nocturne warm-start", "ppo"),
    "runs/expert_sac_twinkle/piano_last.pt": ("SAC Twinkle", "sac"), "runs/expert_sac_nocturne/piano_last.pt": ("SAC Nocturne", "sac"),
}
GROUPS = {"gen": ("Generalists (p1–p6)", "#257de0", "o"), "ppo": ("PPO single-piece experts", "#f47230", "s"),
          "sac": ("SAC single-piece experts", "#00b894", "^")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def pareto(pts):
    """indices of points not dominated (no other point has precision >= and recall >=, one strictly)"""
    keep = []
    for i, (p, r) in enumerate(pts):
        if not any((p2 >= p and r2 >= r and (p2 > p or r2 > r)) for j, (p2, r2) in enumerate(pts) if j != i): keep.append(i)
    return sorted(keep, key=lambda i: pts[i][1])


def load():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "reports/piano/bench/*.json"))):
        d = json.load(open(f)); ck = d["ckpt"]
        lab, grp = NAMES.get(ck, (os.path.basename(f)[:-5], "gen"))
        out.append(dict(label=lab, group=grp, ckpt=ck, **{v: d["summary"][v] for v in d["summary"]}))
    return out


def panel(ax, rows, var, title):
    pts = [(r[var]["precision"], r[var]["recall"]) for r in rows]
    front = pareto(pts); xmax = max(0.3, max(r for _, r in pts) * 1.35)
    for f1 in (0.1, 0.2, 0.3, 0.5):                                     # iso-F1 curves: R = F1·P / (2P − F1)
        P = np.linspace(f1 / 2 + 1e-3, 1, 200); R = f1 * P / (2 * P - f1); m = R <= xmax
        if f1 / (2 - f1) > xmax: continue                                # curve lies right of the plotted range
        ax.plot(R[m], P[m], color=GRID, lw=1, zorder=0)
        ax.text(R[m][-1] + 0.005, 0.985, f"F1 {f1}", color=INK2, fontsize=7, va="top")
    fp = [pts[i] for i in front]
    ax.plot([r for _, r in fp], [p for p, _ in fp], color=INK, lw=2, zorder=2, label="Pareto frontier")
    for g, (name, col, mk) in GROUPS.items():
        idx = [i for i, r in enumerate(rows) if r["group"] == g]
        if not idx: continue
        ax.scatter([pts[i][1] for i in idx], [pts[i][0] for i in idx], s=46, c=col, marker=mk, edgecolors="white",
                   linewidths=1.5, zorder=3, label=name)
    for k, i in enumerate(front):                                        # label the frontier points only, alternating sides
        p, r = pts[i]
        ax.scatter([r], [p], s=150, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
        ax.annotate(f"{rows[i]['label']}  (F1 {rows[i][var]['mean_f1']:.2f})", (r, p), xytext=(9, 2) if k % 2 else (-9, 6), textcoords="offset points",
                    ha="left" if k % 2 else "right", fontsize=8, color=INK, zorder=5)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (share of score notes played)", color=INK); ax.set_ylabel("Precision (share of presses that were right)", color=INK)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    return [rows[i]["label"] for i in front]


def main():
    rows = load()
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), dpi=150)
    fa = panel(axs[0], rows, "asis", "As written (all notes)")
    fw = panel(axs[1], rows, "wuji", "Wuji-adapted (octave-shifted, reachable notes)")
    axs[0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle(f"Every trained piano model on the full-tempo benchmark: RP1M's 20 unseen songs, 27.5 s each (n = {len(rows)} checkpoints)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Precision and recall over (key, 20 ms step). Single-piece experts are scored on songs they never trained on, so they sit near 0.\nRinged points are on the Pareto frontier (no other model has both higher "
             "precision and higher recall). Grey curves: constant F1.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = os.path.join(ROOT, "reports/piano/pareto_precision_recall.png"); fig.savefig(out); print(out)
    print("frontier as written:", fa); print("frontier wuji:", fw)
    for r in sorted(rows, key=lambda r: -r["asis"]["mean_f1"]):
        print(f"{r['label']:26s} {r['group']}  asis P {r['asis']['precision']:.3f} R {r['asis']['recall']:.3f} F1 {r['asis']['mean_f1']:.3f}"
              f"  | wuji P {r['wuji']['precision']:.3f} R {r['wuji']['recall']:.3f} F1 {r['wuji']['mean_f1']:.3f}")


if __name__ == "__main__": main()
