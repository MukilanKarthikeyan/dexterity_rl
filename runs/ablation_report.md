# Grip × hand ablation (2026-12-10)

Question: does the demo video's 95% come from its textbook grip and/or its barely-moving fingers?

Setup, identical for every arm: from scratch, 10M env steps, 48 envs (env seeds 0–47), PPO seed 0, v6 reward
(drop 60, slip 2), curriculum lift 3→6 cm then spawn radius 2→6 cm, no pinch-state pool, sticks and all joints free.
Fixed hand = wrist 6-D + one finger synergy: a line inside the open hand's action box, chosen per grip by the same
search (`src/synergy.py`; tip gap current 2.9–30 mm, textbook 4.7–37 mm).
Eval: last checkpoint, 25 episodes × 4 objects × seeds 7 and 123 = 200 episodes per cell, 95% Wilson CIs.
Medium objects (3–5 cm, uneven proportions) were never trained on.

| Arm | Grip | Hand | Small (trained) | Medium (unseen) | Object drops (small) |
|---|---|---|---|---|---|
| A | current (palm-crossing) | open 26-D | 82% [76–86] | 52% [45–58] | 12.5% |
| B | textbook (video-like) | open 26-D | **0%** [0–2] | 0% [0–2] | 0% |
| C | textbook (video-like) | fixed 7-D | **88%** [83–92] | 25% [20–31] | 2.5% |
| D | current (palm-crossing) | fixed 7-D | 80% [73–85] | 18% [14–24] | 5.0% |
| v6-last (reference) | current | open 26-D | 90% [86–94] | 54% [47–61] | 5.5% |

v6-last was trained from teacher-v5 plus 4 h with a pinch-state pool, so it is a reference, not a step-matched arm.

Findings
1. Textbook grip + fixed fingers (C, the video's recipe) is the best small-object arm: 88%, with the fewest object drops.
   It beats the open-hand current-grip arm A by 6 points (CIs overlap slightly) and drops the object 5× less often.
2. Neither factor alone explains it. The textbook grip with a free 26-D hand (B) never learned to pinch at all (0% for
   all 10M steps). It settled into "hold the sticks still": random exploration over 20 finger targets keeps breaking the
   fragile thumb–index pen pinch. The robust palm-crossing grip learns fine with either hand (A ≈ D on small objects).
3. Fixing the fingers hurts generalisation to larger objects (A 52% vs D 18%; C 25%). Part of that is mechanical: one
   synergy opens the tips to about 30–37 mm, which is narrower than many medium objects.
4. For the video's 95%, the grip and the restricted fingers work together: the textbook grip is the better grip once
   finger exploration is constrained, and it is unusable without that constraint.

Caveats: one training seed per arm (B's failure is an exploration failure, so it may depend on the seed or the initial
action noise; rerunning B with 2 more seeds and with smaller initial finger noise would settle it). The textbook grip
closes its tips to 4.7 mm vs 2.9 mm for the current grip, and the same wrist randomisation spreads its tip heights more
(sd 32 vs 16 mm).

Files: `runs/abl_{A,B,C,D}_*` (checkpoints), `runs/eval_abl_*` (eval.json + videos), `runs/stage_videos/grid_cube.mp4`
(progress at 0/0.9/2.5/5.1/7.6/10M steps), scripts `runs/ablation.sh`, `runs/eval_ablation.sh`, `runs/stage_videos.sh`.
